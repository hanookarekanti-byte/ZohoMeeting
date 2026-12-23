from pathlib import Path
from datetime import datetime

path = Path("whisperx_full_diarization/run_pipeline.py")
source = path.read_text(encoding="utf-8")

def replace_once(old, new, label):
    global source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}. "
            "No changes have been written."
        )
    source = source.replace(old, new, 1)
    print(f"[PATCHED] {label}")

# 1. Add the safe OmegaConf allowlist and automatic device selection.
replace_once(
'''import torch
import whisperx
from whisperx.diarize import DiarizationPipeline
''',
'''import torch
from omegaconf import ListConfig

# Allow the specific OmegaConf class required by the trusted
# Pyannote checkpoint while retaining PyTorch safe loading.
torch.serialization.add_safe_globals([ListConfig])

import whisperx
from whisperx.diarize import DiarizationPipeline

# Select GPU when available; otherwise use CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"


def set_device(device):
    global DEVICE, COMPUTE_TYPE

    DEVICE = device
    COMPUTE_TYPE = "float16" if device == "cuda" else "int8"

    print(
        f"\\n[DEVICE] Selected: {DEVICE} | "
        f"Compute type: {COMPUTE_TYPE}",
        flush=True
    )


def is_cuda_failure(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True

    message = str(exc).lower()

    cuda_markers = (
        "cuda",
        "cudnn",
        "cublas",
        "out of memory",
        "device-side assert",
        "no kernel image",
        "insufficient driver",
        "driver shutting down"
    )

    return any(marker in message for marker in cuda_markers)


def release_gpu_memory():
    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception:
            pass

    gc.collect()
''',
"Safe loading and GPU configuration"
)

# 2. Record which device processed each completed chunk.
replace_once(
'''            chunk["status"] = "completed"

            print(
''',
'''            chunk["status"] = "completed"
            chunk["device"] = DEVICE
            chunk["compute_type"] = COMPUTE_TYPE

            print(
''',
"Chunk device checkpoint"
)

# 3. Replace the ASR and alignment execution with GPU-first fallback.
replace_once(
'''    # Step 1: WhisperX chunk processing.
    asr_model, align_model, metadata = load_models(
        args.model,
        args.language
    )

    process_all_chunks(
        audio_path,
        manifest["chunks"],
        manifest,
        asr_model,
        align_model,
        metadata,
        args.batch_size,
        args.language,
        manifest_path
    )

    del asr_model, align_model, metadata
    gc.collect()

    # Step 2: Global speaker diarization.
    if not args.no_diarize:

        diarization_segments = global_diarization(
            audio_path,
            token,
            manifest,
            manifest_path,
            force=args.force_diarization
        )

    else:
        print("\\n[DIARIZATION] Disabled by user.")
        diarization_segments = []
''',
'''    # Step 1: WhisperX ASR and alignment.
    print(
        f"\\n[DEVICE] Initial selection: {DEVICE} "
        f"({COMPUTE_TYPE})",
        flush=True
    )

    asr_model = None
    align_model = None
    metadata = None

    try:
        asr_model, align_model, metadata = load_models(
            args.model,
            args.language
        )

        process_all_chunks(
            audio_path,
            manifest["chunks"],
            manifest,
            asr_model,
            align_model,
            metadata,
            args.batch_size,
            args.language,
            manifest_path
        )

    except Exception as exc:
        if DEVICE != "cuda" or not is_cuda_failure(exc):
            raise

        print(
            "\\n[GPU FALLBACK] CUDA failed during ASR/alignment: "
            f"{type(exc).__name__}: {exc}",
            flush=True
        )
        print(
            "[GPU FALLBACK] Releasing GPU models and retrying "
            "unfinished chunks on CPU.",
            flush=True
        )

        asr_model = None
        align_model = None
        metadata = None
        release_gpu_memory()

        set_device("cpu")

        asr_model, align_model, metadata = load_models(
            args.model,
            args.language
        )

        # Completed chunks are reused by the checkpoint mechanism.
        process_all_chunks(
            audio_path,
            manifest["chunks"],
            manifest,
            asr_model,
            align_model,
            metadata,
            args.batch_size,
            args.language,
            manifest_path
        )

    del asr_model, align_model, metadata
    release_gpu_memory()

    # Step 2: Global speaker diarization.
    diarization_device = None

    if not args.no_diarize:

        try:
            diarization_device = DEVICE

            diarization_segments = global_diarization(
                audio_path,
                token,
                manifest,
                manifest_path,
                force=args.force_diarization
            )

        except Exception as exc:
            if DEVICE != "cuda" or not is_cuda_failure(exc):
                raise

            print(
                "\\n[GPU FALLBACK] CUDA failed during diarization: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )
            print(
                "[GPU FALLBACK] Retrying speaker diarization on CPU.",
                flush=True
            )

            release_gpu_memory()
            set_device("cpu")
            diarization_device = "cpu"

            diarization_segments = global_diarization(
                audio_path,
                token,
                manifest,
                manifest_path,
                force=args.force_diarization
            )

    else:
        print("\\n[DIARIZATION] Disabled by user.")
        diarization_segments = []
'''
,
"GPU-first ASR and diarization fallback"
)

# 4. Report actual devices used by the completed chunks.
replace_once(
'''    final_data["processing"] = {

        "model": args.model,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "chunk_seconds": args.chunk_seconds,
''',
'''    chunk_devices = sorted({
        chunk.get("device", "unknown")
        for chunk in manifest["chunks"]
        if chunk.get("status") == "completed"
    })

    final_data["processing"] = {

        "model": args.model,
        "device": (
            chunk_devices[0]
            if len(chunk_devices) == 1
            else "mixed"
        ),
        "asr_devices": chunk_devices,
        "diarization_device": diarization_device,
        "compute_types": sorted({
            chunk.get("compute_type", "unknown")
            for chunk in manifest["chunks"]
            if chunk.get("status") == "completed"
        }),
        "chunk_seconds": args.chunk_seconds,
'''
,
"Actual processing device reporting"
)

# Create a timestamped backup before writing.
backup = path.with_name(
    path.name + ".backup_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)
backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
path.write_text(source, encoding="utf-8")

print("\\n[BACKUP]", backup)
print("[SUCCESS] GPU-first / CPU-fallback patch applied.")
