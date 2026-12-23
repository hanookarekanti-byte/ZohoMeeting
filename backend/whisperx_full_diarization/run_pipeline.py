
import os
import re
import gc
import json
import argparse
import sys
import subprocess
import wave
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import DATA_DIR, MODEL_CACHE_DIR, RECORDING_DIR, get_ffmpeg_bin
from device_policy import select_diarization_device

DEFAULT_AUDIO = RECORDING_DIR / "audio.wav"

OUTPUT_DIR = Path(
    os.environ.get(
        "WHISPERX_OUTPUT_DIR",
        str(Path(__file__).resolve().parent / "output"),
    )
).expanduser().resolve()

FFMPEG_BIN = get_ffmpeg_bin()

DEVICE = "cpu"
COMPUTE_TYPE = "int8"


# ============================================================
# 2. ENVIRONMENT SETUP
# ============================================================

def setup_environment():

    runtime = OUTPUT_DIR / "runtime"

    (runtime / "temp").mkdir(parents=True, exist_ok=True)
    hf_cache = MODEL_CACHE_DIR / "huggingface"
    torch_cache = MODEL_CACHE_DIR / "torch"
    for directory in (
        hf_cache,
        hf_cache / "hub",
        hf_cache / "xet",
        torch_cache,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    os.environ["TEMP"] = str(runtime / "temp")
    os.environ["TMP"] = str(runtime / "temp")
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["HF_XET_CACHE"] = str(hf_cache / "xet")
    os.environ["TORCH_HOME"] = str(torch_cache)
    os.environ["XDG_CACHE_HOME"] = str(hf_cache)

    # Keep this handle alive throughout the process.
    if FFMPEG_BIN and FFMPEG_BIN.is_dir():
        return os.add_dll_directory(str(FFMPEG_BIN))

    return None


# ============================================================
# 3. IMPORT HEAVY LIBRARIES AFTER ENVIRONMENT SETUP
# ============================================================

# Run setup before importing torch and whisperx.
_dll_handle = setup_environment()

import torch
import typing
import collections
from omegaconf import ListConfig
from omegaconf.base import ContainerMetadata

# Allow the specific OmegaConf classes required by the trusted
# Pyannote checkpoint while retaining PyTorch safe loading.
torch.serialization.add_safe_globals([ListConfig, ContainerMetadata, typing.Any, list, collections.defaultdict])

import whisperx
from whisperx.diarize import DiarizationPipeline

# Prefer a working GPU, allow a CPU-only install, and support an explicit CPU
# override for machines with limited GPU memory.
DEVICE_MODE = os.getenv("ZOHOMEETINGIQ_DEVICE", "auto").strip().lower()
if DEVICE_MODE not in {"auto", "cpu", "cuda"}:
    raise ValueError("ZOHOMEETINGIQ_DEVICE must be auto, cpu, or cuda.")
if DEVICE_MODE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError(
        "ZOHOMEETINGIQ_DEVICE=cuda was requested, but CUDA is unavailable."
    )
DEVICE = (
    "cuda"
    if DEVICE_MODE != "cpu" and torch.cuda.is_available()
    else "cpu"
)
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"


def set_device(device):
    global DEVICE, COMPUTE_TYPE

    DEVICE = device
    COMPUTE_TYPE = "float16" if device == "cuda" else "int8"

    print(
        f"\n[DEVICE] Selected: {DEVICE} | "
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


# ============================================================
# 4. JSON CHECKPOINT UTILITIES
# ============================================================

def save_json(path, data):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temp_path, path)


def load_json(path, default=None):

    if not Path(path).exists():
        return default

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# 5. HUGGING FACE TOKEN
# ============================================================

def load_hf_token(explicit_token=None):

    if explicit_token:
        return explicit_token.strip().strip("'\"")

    keys = (
        "HugginfaceToken",
        "HF_TOKEN",
        "HUGGINGFACE_TOKEN"
    )

    for key in keys:
        value = os.getenv(key)

        if value:
            return value.strip().strip("'\"")

    env_paths = [
        PROJECT_ROOT / ".env",
        Path.cwd() / ".env"
    ]

    for env_path in env_paths:

        if not env_path.is_file():
            continue

        for line in env_path.read_text(
            encoding="utf-8"
        ).splitlines():

            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)

            if key.strip() in keys:
                return value.strip().strip("'\"")

    return None


# ============================================================
# 6. AUDIO INFORMATION
# ============================================================

def get_audio_duration(audio_path):

    with wave.open(str(audio_path), "rb") as wav:

        frames = wav.getnframes()
        sample_rate = wav.getframerate()

        return frames / float(sample_rate)


# ============================================================
# 7. CHUNK PLANNING
# ============================================================

def create_chunk_plan(
    duration,
    chunk_seconds=300,
    overlap_seconds=2
):

    chunks = []

    core_start = 0.0
    index = 0

    while core_start < duration:

        core_end = min(
            duration,
            core_start + chunk_seconds
        )

        # Context overlap around adjacent chunks.
        audio_start = max(
            0.0,
            core_start - overlap_seconds
        )

        audio_end = min(
            duration,
            core_end + overlap_seconds
        )

        chunks.append({

            "chunk_id": f"chunk_{index:03d}",

            "core_start": round(core_start, 3),
            "core_end": round(core_end, 3),

            "audio_start": round(audio_start, 3),
            "audio_end": round(audio_end, 3),

            "status": "pending",
            "attempts": 0,
            "error": None

        })

        index += 1
        core_start = core_end

    return chunks


# ============================================================
# 8. CREATE / LOAD MANIFEST
# ============================================================

def initialize_manifest(
    audio_path,
    duration,
    chunks,
    manifest_path,
    chunk_seconds,
    overlap_seconds
):

    old = load_json(manifest_path)

    if old:

        if Path(old["audio_path"]).resolve() != audio_path.resolve():
            raise RuntimeError(
                "Checkpoint belongs to another audio file."
            )

        if abs(old["duration"] - duration) > 0.1:
            raise RuntimeError(
                "Audio duration changed. Use a fresh output folder."
            )

        if (
            old.get("chunk_seconds") != chunk_seconds
            or old.get("overlap_seconds") != overlap_seconds
            or len(old.get("chunks", [])) != len(chunks)
        ):
            raise RuntimeError(
                "Chunk configuration differs from the saved checkpoint. "
                "Use the same --chunk-seconds and --overlap-seconds, "
                "or remove the whisperx_chunk_pipeline output folder before starting fresh."
            )

        old_chunks = {
            c["chunk_id"]: c
            for c in old["chunks"]
        }

        for chunk in chunks:

            previous = old_chunks.get(chunk["chunk_id"])

            if previous:

                chunk["status"] = previous.get("status", "pending")
                chunk["attempts"] = previous.get("attempts", 0)
                chunk["error"] = previous.get("error")

        # Preserve the saved chunk plan and its checkpoint statuses.
        old["chunks"] = [
            {
                **chunk,
                "status": old_chunks.get(chunk["chunk_id"], {}).get("status", "pending"),
                "attempts": old_chunks.get(chunk["chunk_id"], {}).get("attempts", 0),
                "error": old_chunks.get(chunk["chunk_id"], {}).get("error")
            }
            for chunk in chunks
        ]
        return old

    return {

        "audio_path": str(audio_path.resolve()),
        "duration": duration,

        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,

        "chunks": chunks,

        "diarization_status": "pending",
        "final_status": "pending"

    }


# ============================================================
# 9. EXTRACT AUDIO CHUNKS
# ============================================================

def extract_chunk(audio_path, chunk):

    audio_dir = OUTPUT_DIR / "chunks" / "audio"

    audio_dir.mkdir(parents=True, exist_ok=True)

    wav_path = audio_dir / f"{chunk['chunk_id']}.wav"

    # Reuse an existing extracted chunk.
    if wav_path.exists() and wav_path.stat().st_size > 0:
        return wav_path

    if FFMPEG_BIN is None:
        raise FileNotFoundError(
            "FFmpeg was not detected. Install FFmpeg and ensure it is available on PATH."
        )

    ffmpeg = FFMPEG_BIN / "ffmpeg.exe"

    if not ffmpeg.is_file():
        raise FileNotFoundError(
            f"FFmpeg not found: {ffmpeg}"
        )

    duration = (
        chunk["audio_end"] - chunk["audio_start"]
    )

    command = [

        str(ffmpeg),

        "-hide_banner",
        "-loglevel", "error",
        "-y",

        "-ss", str(chunk["audio_start"]),
        "-i", str(audio_path),

        "-t", str(duration),

        "-vn",
        "-ac", "1",
        "-ar", "16000",

        "-c:a", "pcm_s16le",

        str(wav_path)

    ]

    subprocess.run(command, check=True)

    if not wav_path.exists() or wav_path.stat().st_size == 0:
        raise RuntimeError("Chunk extraction produced an empty file.")

    return wav_path


# ============================================================
# 10. LOAD WHISPERX MODELS
# ============================================================

def load_models(model_name, language):

    print("\n[MODEL] Loading WhisperX ASR model...", flush=True)

    model_source = resolve_asr_model_source(model_name)
    if model_source != model_name:
        print(f"[MODEL] Reusing local ASR model: {model_source}", flush=True)

    asr_model = whisperx.load_model(
        model_source,
        DEVICE,
        compute_type=COMPUTE_TYPE,
        language=language
    )

    print("[MODEL] Loading alignment model...", flush=True)

    align_model, metadata = whisperx.load_align_model(
        language_code=language,
        device=DEVICE
    )

    return asr_model, align_model, metadata


def resolve_asr_model_source(model_name):
    model_path = Path(model_name).expanduser()
    if model_path.is_dir():
        return str(model_path.resolve())

    repo_id = (
        model_name
        if "/" in model_name
        else f"Systran/faster-whisper-{model_name}"
    )
    cache_folder = "models--" + repo_id.replace("/", "--")
    recordings_dir = DATA_DIR / "recordings"

    if recordings_dir.is_dir():
        pattern = f"*/_whisperx/runtime/hf_cache/hub/{cache_folder}/snapshots/*"
        for snapshot in recordings_dir.glob(pattern):
            required_files = ("model.bin", "config.json", "tokenizer.json")
            if all((snapshot / name).is_file() for name in required_files):
                return str(snapshot.resolve())

    return model_name


# ============================================================
# 11. TRANSCRIBE AND ALIGN ONE CHUNK
# ============================================================

def process_chunk(
    wav_path,
    asr_model,
    align_model,
    metadata,
    batch_size,
    language
):

    audio = whisperx.load_audio(str(wav_path))

    print("    [ASR] Transcribing...", flush=True)

    result = asr_model.transcribe(
        audio,
        batch_size=batch_size
    )

    # Preserve original ASR segments before alignment.
    raw_asr_segments = []

    for index, segment in enumerate(result.get("segments", [])):
        raw_asr_segments.append({
            "segment_id": index,
            "text": (segment.get("text") or "").strip(),
            "start": segment.get("start"),
            "end": segment.get("end"),
            "avg_logprob": segment.get("avg_logprob"),
            "no_speech_prob": segment.get("no_speech_prob")
        })

    print("    [ALIGN] Generating word timestamps...", flush=True)

    aligned = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        DEVICE,
        return_char_alignments=False
    )

    words = []
    fallback_segments = []

    for segment_index, segment in enumerate(
        aligned.get("segments", [])
    ):

        segment_words = segment.get("words") or []

        if not segment_words:

            text = (segment.get("text") or "").strip()

            if text:
                fallback_segments.append({
                    "segment_id": segment_index,
                    "text": text,
                    "start": segment.get("start"),
                    "end": segment.get("end")
                })

            continue

        for word in segment_words:

            word_text = (word.get("word") or "").strip()

            start = word.get("start")
            end = word.get("end")
            score = word.get("score")

            if not word_text or start is None or end is None:
                continue

            start = float(start)
            end = float(end)

            duration = end - start

            quality_flags = []

            if duration <= 0:
                quality_flags.append("INVALID_DURATION")

            elif duration > 2.0:
                quality_flags.append("LONG_WORD_DURATION")

            if score is not None and float(score) < 0.40:
                quality_flags.append("LOW_ALIGNMENT_SCORE")

            words.append({

                "text": word_text,
                "start": start,
                "end": end,

                "alignment_score": (
                    float(score) if score is not None else None
                ),

                "duration": round(duration, 3),

                "quality_flags": quality_flags,

                "alignment_segment_id": segment_index

            })

    flagged_words = sum(
        1 for word in words if word["quality_flags"]
    )

    print(
        f"    [ALIGN] Words: {len(words)}, "
        f"flagged for review: {flagged_words}",
        flush=True
    )

    del audio
    gc.collect()

    return {
        "language": result.get("language", language),

        "raw_asr_segments": raw_asr_segments,

        "words": words,

        "fallback_segments": fallback_segments
    }


# ============================================================
# 12. PROCESS ALL CHUNKS WITH CHECKPOINTS
# ============================================================

def process_all_chunks(
    audio_path,
    chunks,
    manifest,
    asr_model,
    align_model,
    metadata,
    batch_size,
    language,
    manifest_path
):

    transcript_dir = (
        OUTPUT_DIR / "chunks" / "transcripts"
    )

    transcript_dir.mkdir(parents=True, exist_ok=True)

    total = len(chunks)

    for index, chunk in enumerate(chunks, 1):

        chunk_id = chunk["chunk_id"]

        output_path = (
            transcript_dir / f"{chunk_id}.json"
        )

        if chunk["status"] == "completed" and output_path.exists():

            try:
                cached = load_json(output_path)

                if cached and cached.get("chunk_id") == chunk_id:

                    print(
                        f"\n[{index}/{total}] {chunk_id}: SKIPPED (checkpoint exists)",
                        flush=True
                    )

                    continue

            except Exception:
                pass

        print(
            f"\n[{index}/{total}] Processing {chunk_id}",
            flush=True
        )

        chunk["status"] = "processing"
        chunk["attempts"] += 1
        chunk["error"] = None

        save_json(manifest_path, manifest)

        try:

            print("    [EXTRACT] Preparing chunk...", flush=True)

            wav_path = extract_chunk(audio_path, chunk)

            result = process_chunk(
                wav_path,
                asr_model,
                align_model,
                metadata,
                batch_size,
                language
            )

            result.update({

                "chunk_id": chunk_id,

                "audio_start": chunk["audio_start"],
                "audio_end": chunk["audio_end"],

                "core_start": chunk["core_start"],
                "core_end": chunk["core_end"]

            })

            save_json(output_path, result)

            chunk["status"] = "completed"
            chunk["device"] = DEVICE
            chunk["compute_type"] = COMPUTE_TYPE

            print(
                f"    [SAVED] {len(result['words'])} words",
                flush=True
            )

        except Exception as exc:

            chunk["status"] = "failed"
            chunk["error"] = f"{type(exc).__name__}: {exc}"

            save_json(manifest_path, manifest)

            raise

        save_json(manifest_path, manifest)

        gc.collect()


def completed_chunk_transcripts_available(chunks):
    if not chunks:
        return False

    transcript_dir = OUTPUT_DIR / "chunks" / "transcripts"
    for chunk in chunks:
        if chunk.get("status") != "completed":
            return False
        path = transcript_dir / "{}.json".format(chunk.get("chunk_id"))
        try:
            cached = load_json(path)
        except (OSError, json.JSONDecodeError):
            return False
        if (
            not isinstance(cached, dict)
            or cached.get("chunk_id") != chunk.get("chunk_id")
        ):
            return False
    return True


# ============================================================
# 13. GLOBAL PYANNOTE DIARIZATION
# ============================================================


def global_diarization(
    audio_path,
    token,
    manifest,
    manifest_path,
    force=False,
    device=None,
):

    diarization_path = OUTPUT_DIR / "diarization.json"

    if (
        not force
        and manifest["diarization_status"] == "completed"
        and diarization_path.exists()
    ):
        print("\n[DIARIZATION] Reusing saved global diarization.")
        return load_json(diarization_path)

    print(
        "\n[DIARIZATION] Loading Pyannote pipeline...",
        flush=True
    )

    pipeline_device = device or DEVICE
    pipeline = DiarizationPipeline(
        token=token,
        device=pipeline_device
    )

    print(
        f"[DIARIZATION] Processing the complete recording on {pipeline_device}.",
        flush=True
    )

    audio = whisperx.load_audio(str(audio_path))

    # WhisperX 3.8.6 returns a pandas DataFrame here.
    diarization_df = pipeline(audio)

    required_columns = {"start", "end", "speaker"}

    if not required_columns.issubset(diarization_df.columns):
        raise RuntimeError(
            "Unexpected diarization DataFrame columns: "
            f"{list(diarization_df.columns)}"
        )

    segments = []

    for _, row in diarization_df.iterrows():

        speaker = row["speaker"]

        if speaker is None or str(speaker).lower() == "nan":
            continue

        start = float(row["start"])
        end = float(row["end"])

        if end <= start:
            continue

        segments.append({
            "speaker_id": str(speaker),
            "start": start,
            "end": end
        })

    segments.sort(
        key=lambda x: (x["start"], x["end"])
    )

    if not segments:
        raise RuntimeError(
            "Diarization returned no valid speaker segments."
        )

    save_json(diarization_path, segments)

    manifest["diarization_status"] = "completed"
    save_json(manifest_path, manifest)

    print(
        f"[DIARIZATION] Completed: {len(segments)} segments",
        flush=True
    )

    del diarization_df, pipeline, audio
    gc.collect()

    return segments


# ============================================================
# 14. MAP GLOBAL SPEAKERS TO WORDS
# ============================================================

def assign_speakers(words, diarization_segments):

    for word in words:

        word_start = word["start"]
        word_end = word["end"]

        best_speaker = None
        best_overlap = 0.0

        for segment in diarization_segments:

            if segment["end"] <= word_start:
                continue

            if segment["start"] >= word_end:
                break

            overlap = max(
                0.0,
                min(word_end, segment["end"])
                - max(word_start, segment["start"])
            )

            if overlap > best_overlap:

                best_overlap = overlap
                best_speaker = segment["speaker_id"]

        word["speaker_id"] = (
            best_speaker or "SPEAKER_UNKNOWN"
        )

    return words


# ============================================================
# 15. MERGE CHUNKS INTO ONE WORD LIST
# ============================================================

def collect_words(chunks, duration):

    all_words = []
    fallback = []

    transcript_dir = (
        OUTPUT_DIR / "chunks" / "transcripts"
    )

    for chunk in chunks:

        if chunk["status"] != "completed":
            raise RuntimeError(
                f"Chunk is not complete: {chunk['chunk_id']}"
            )

        path = (
            transcript_dir / f"{chunk['chunk_id']}.json"
        )

        data = load_json(path)

        if not data:
            raise RuntimeError(f"Missing chunk output: {path}")

        offset = chunk["audio_start"]

        core_start = chunk["core_start"]
        core_end = chunk["core_end"]

        # Use only the non-overlap ownership interval.
        for word in data["words"]:

            start = offset + word["start"]
            end = offset + word["end"]

            midpoint = (start + end) / 2

            if core_start <= midpoint < core_end or (
                core_end == duration and midpoint <= core_end
            ):

                all_words.append({

                    "text": word["text"],
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "source_chunk": chunk["chunk_id"]

                })

        for segment in data["fallback_segments"]:

            if segment["start"] is None or segment["end"] is None:
                continue

            start = offset + segment["start"]
            end = offset + segment["end"]

            midpoint = (start + end) / 2

            if core_start <= midpoint < core_end:

                fallback.append({

                    "text": segment["text"],
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "source_chunk": chunk["chunk_id"]

                })

    all_words.sort(
        key=lambda x: (x["start"], x["end"])
    )

    return all_words, fallback


# ============================================================
# 16. BUILD CONVERSATIONAL TURNS
# ============================================================

def clean_text(words):

    text = " ".join(words)

    # Avoid spaces before common punctuation.
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    return text.strip()


def build_conversation(words, fallback, recording_id, duration):

    turns = []
    current = None

    for word in words:

        speaker = word["speaker_id"]
        start = word["start"]
        end = word["end"]

        new_turn = (
            current is None
            or current["speaker_id"] != speaker
            or start - current["end"] > 1.2
        )

        if new_turn:

            if current:
                turns.append(current)

            current = {

                "speaker_id": speaker,
                "start": start,
                "end": end,
                "words": [],
                "source_chunks": set()

            }

        current["words"].append({

            "text": word["text"],
            "start": start,
            "end": end

        })

        current["end"] = max(current["end"], end)

        current["source_chunks"].add(
            word["source_chunk"]
        )

    if current:
        turns.append(current)

    # Preserve segments that could not be word-aligned.
    for segment in fallback:

        turns.append({

            "speaker_id": "SPEAKER_UNKNOWN",
            "start": segment["start"],
            "end": segment["end"],
            "words": [],
            "fallback_text": segment["text"],
            "source_chunks": {segment["source_chunk"]}

        })

    turns.sort(
        key=lambda x: (x["start"], x["end"])
    )

    conversation = []

    for index, turn in enumerate(turns):

        text = turn.get("fallback_text")

        if text is None:
            text = clean_text(
                [w["text"] for w in turn["words"]]
            )

        overlap = any(
            other_index != index
            and other["start"] < turn["end"]
            and other["end"] > turn["start"]
            for other_index, other in enumerate(turns)
        )

        item = {

            "turn_id": f"TURN_{index + 1:04d}",
            "speaker_id": turn["speaker_id"],
            "start": round(turn["start"], 3),
            "end": round(turn["end"], 3),
            "text": text,
            "overlap": overlap,
            "source_chunks": sorted(turn["source_chunks"])

        }

        if turn["words"]:
            item["words"] = turn["words"]
        else:
            item["word_timestamps_available"] = False

        conversation.append(item)

    speaker_ids = sorted({

        turn["speaker_id"]
        for turn in conversation
        if turn["speaker_id"] != "SPEAKER_UNKNOWN"

    })

    return {

        "recording_id": recording_id,
        "duration_seconds": round(duration, 3),

        "speaker_ids": speaker_ids,

        "conversation": conversation,

        "notes": [

            "Speaker IDs represent diarization clusters, not verified real-world identities.",
            "Words are assigned using temporal overlap with global diarization segments.",
            "Overlapping speech may require additional validation.",
            "Turns without word-level alignment are explicitly marked."

        ]

    }


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

def validate_transcript(data, duration):

    errors = []

    previous_start = -1

    for turn in data["conversation"]:

        start = turn["start"]
        end = turn["end"]

        if start < 0 or end < start:
            errors.append(
                f"Invalid timestamps: {turn['turn_id']}"
            )

        if end > duration + 1:
            errors.append(
                f"Timestamp exceeds audio duration: {turn['turn_id']}"
            )

        if start < previous_start:
            errors.append(
                f"Conversation order error: {turn['turn_id']}"
            )

        previous_start = start

        for word in turn.get("words", []):

            if word["start"] < start - 0.1:
                errors.append(
                    f"Word starts before turn: {turn['turn_id']}"
                )

            if word["end"] > end + 0.1:
                errors.append(
                    f"Word ends after turn: {turn['turn_id']}"
                )

    if errors:
        raise RuntimeError(
            "Validation failed:\n" + "\n".join(errors[:30])
        )

    return {

        "valid": True,
        "turn_count": len(data["conversation"]),
        "speaker_count": len(data["speaker_ids"])

    }


# ============================================================
# 18. MAIN PIPELINE
# ============================================================

def run_pipeline(args):

    audio_path = args.audio.resolve()

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.no_diarize:
        token = load_hf_token(args.hf_token)

        if not token:
            raise RuntimeError(
                "Hugging Face token not found. "
                "Configure HF_TOKEN in your .env file."
            )
    else:
        token = None

    torch.set_num_threads(2)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    duration = get_audio_duration(audio_path)

    recording_id = audio_path.parent.name or audio_path.stem

    chunks = create_chunk_plan(
        duration,
        args.chunk_seconds,
        args.overlap_seconds
    )

    manifest_path = OUTPUT_DIR / "manifest.json"

    manifest = initialize_manifest(
        audio_path,
        duration,
        chunks,
        manifest_path,
        args.chunk_seconds,
        args.overlap_seconds
    )

    print("\n====================================")
    print("WHISPERX CHUNK PIPELINE")
    print("====================================")

    print(f"Recording: {recording_id}")
    print(f"Duration: {duration / 60:.2f} minutes")
    print(f"Chunks: {len(chunks)}")
    print(f"Output: {OUTPUT_DIR}")

    save_json(manifest_path, manifest)

    # Step 1: WhisperX ASR and alignment.
    print(
        f"\n[DEVICE] Initial selection: {DEVICE} "
        f"({COMPUTE_TYPE})",
        flush=True
    )

    asr_model = None
    align_model = None
    metadata = None

    if completed_chunk_transcripts_available(manifest["chunks"]):
        print(
            "[ASR] Reusing saved chunk transcripts; model loading skipped.",
            flush=True,
        )
    else:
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
            if (
                DEVICE != "cuda"
                or DEVICE_MODE != "auto"
                or not is_cuda_failure(exc)
            ):
                raise

            print(
                "\n[GPU FALLBACK] CUDA failed during ASR/alignment: "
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
    free_cuda_bytes = None
    total_cuda_bytes = None
    if DEVICE == "cuda" and DEVICE_MODE == "auto":
        try:
            free_cuda_bytes, total_cuda_bytes = torch.cuda.mem_get_info()
        except RuntimeError as exc:
            print(
                "[DEVICE] Could not query free CUDA memory; "
                f"using CPU diarization: {exc}",
                flush=True,
            )

    diarization_device = select_diarization_device(
        DEVICE_MODE,
        DEVICE,
        free_cuda_bytes,
        total_cuda_bytes,
    )
    if DEVICE == "cuda" and diarization_device == "cpu":
        print(
            "[DEVICE] Limited free CUDA memory; using CPU for diarization.",
            flush=True,
        )

    if not args.no_diarize:

        try:
            diarization_segments = global_diarization(
                audio_path,
                token,
                manifest,
                manifest_path,
                force=args.force_diarization,
                device=diarization_device,
            )

        except Exception as exc:
            if (
                diarization_device != "cuda"
                or DEVICE_MODE != "auto"
                or not is_cuda_failure(exc)
            ):
                raise

            print(
                "\n[GPU FALLBACK] CUDA failed during diarization: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )
            print(
                "[GPU FALLBACK] Retrying speaker diarization on CPU.",
                flush=True
            )

            release_gpu_memory()
            diarization_device = "cpu"

            diarization_segments = global_diarization(
                audio_path,
                token,
                manifest,
                manifest_path,
                force=args.force_diarization,
                device=diarization_device,
            )

    else:
        print("\n[DIARIZATION] Disabled.")
        diarization_segments = []

    # Step 3: Merge.
    print("\n[MERGE] Collecting chunk transcripts...", flush=True)

    words, fallback = collect_words(
        manifest["chunks"],
        duration
    )

    print(f"[MERGE] Total aligned words: {len(words)}")

    if not words and not fallback:
        reason = (
            "WhisperX found no speech to transcribe. Verify that the selected "
            "audio contains audible speech and that --language is correct."
        )
        manifest["final_status"] = "no_speech"
        manifest["failure_reason"] = reason
        save_json(manifest_path, manifest)
        raise RuntimeError(reason)

    words = assign_speakers(
        words,
        diarization_segments
    )

    final_data = build_conversation(
        words,
        fallback,
        recording_id,
        duration
    )

    # Step 4: Validate.
    print("[VALIDATION] Checking final transcript...", flush=True)

    final_data["validation"] = validate_transcript(
        final_data,
        duration
    )

    chunk_devices = sorted({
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
        "overlap_seconds": args.overlap_seconds,
        "diarization": (
            "disabled" if args.no_diarize else "global_full_recording"
        )

    }

    final_path = OUTPUT_DIR / "final_transcript.json"

    save_json(final_path, final_data)

    manifest["final_status"] = "completed"

    save_json(manifest_path, manifest)

    print("\n====================================")
    print("PIPELINE COMPLETED")
    print("====================================")

    print(f"Final JSON: {final_path}")
    print(f"Turns: {len(final_data['conversation'])}")
    print(f"Speakers: {len(final_data['speaker_ids'])}")
    print(f"Words: {len(words)}")


# ============================================================
# 19. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        type=Path,
        default=DEFAULT_AUDIO
    )

    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=300
    )

    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=2
    )

    parser.add_argument(
        "--model",
        default="base"
    )

    parser.add_argument(
        "--language",
        default="en"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--hf-token",
        default=None
    )

    parser.add_argument(
        "--no-diarize",
        action="store_true"
    )

    parser.add_argument(
        "--force-diarization",
        action="store_true"
    )

    args = parser.parse_args()

    run_pipeline(args)

