import os
import json
import argparse
import sys
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION & ENVIRONMENT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import RECORDING_DIR, get_ffmpeg_bin, configure_runtime

AUDIO_FILE = RECORDING_DIR / "audio.wav"
OUTPUT_FILE = RECORDING_DIR / "whisperx_transcript.json"

MODEL_NAME = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BATCH_SIZE = 2

FFMPEG_BIN = get_ffmpeg_bin()

def setup_environment():
    """Configure CPU thread limits and FFmpeg DLL loading."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    dll_handle = None
    if FFMPEG_BIN and FFMPEG_BIN.is_dir():
        dll_handle = os.add_dll_directory(str(FFMPEG_BIN))
    return dll_handle

# Configure project-local caches and FFmpeg before importing torch / whisperx
configure_runtime()
_dll_handle = setup_environment()

import torch
import whisperx
from whisperx.diarize import DiarizationPipeline


def load_env_token():
    """Reads Hugging Face token from .env file or environment variables."""
    # 1. Check current system / shell environment
    for key in ("HugginfaceToken", "HF_TOKEN", "HUGGINGFACE_TOKEN"):
        val = os.getenv(key)
        if val:
            return val.strip().strip("'\"")

    # 2. Parse .env file directly if present in PROJECT_ROOT or current directory
    env_paths = [PROJECT_ROOT / ".env", Path(".env")]
    for path in env_paths:
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip().strip("'\"")
                            if k in ("HugginfaceToken", "HF_TOKEN", "HUGGINGFACE_TOKEN"):
                                return v
            except Exception:
                pass
    return None


def format_conversational_turns(aligned_result, recording_id="recording_001"):
    """
    Groups aligned words by speaker into conversational turns
    and checks for temporal overlapping.
    """
    raw_segments = aligned_result.get("segments", [])
    if not raw_segments:
        return {"recording_id": recording_id, "conversation": []}

    turns = []
    current_turn = None

    for seg in raw_segments:
        seg_speaker = seg.get("speaker", "SPEAKER_UNKNOWN")
        words = seg.get("words", [])

        if not words:
            text = seg.get("text", "").strip()
            start = round(seg.get("start", 0.0), 2)
            end = round(seg.get("end", 0.0), 2)
            if text:
                turns.append({
                    "speaker_id": seg_speaker,
                    "start": start,
                    "end": end,
                    "text": text
                })
            continue

        for w in words:
            word_text = w.get("word", "").strip()
            if not word_text:
                continue

            speaker = w.get("speaker", seg_speaker)
            start = round(w.get("start", seg.get("start", 0.0)), 2)
            end = round(w.get("end", seg.get("end", 0.0)), 2)

            if current_turn is None:
                current_turn = {
                    "speaker_id": speaker,
                    "start": start,
                    "end": end,
                    "words": [word_text]
                }
            elif current_turn["speaker_id"] == speaker and (start - current_turn["end"]) < 1.5:
                current_turn["words"].append(word_text)
                current_turn["end"] = end
            else:
                current_turn["text"] = " ".join(current_turn.pop("words"))
                turns.append(current_turn)
                current_turn = {
                    "speaker_id": speaker,
                    "start": start,
                    "end": end,
                    "words": [word_text]
                }

    if current_turn and "words" in current_turn:
        current_turn["text"] = " ".join(current_turn.pop("words"))
        turns.append(current_turn)

    formatted_conversation = []
    for i, turn in enumerate(turns):
        turn_id = f"TURN_{i+1:03d}"
        is_overlapping = False
        if i > 0 and turn["start"] < turns[i - 1]["end"]:
            is_overlapping = True
        if i < len(turns) - 1 and turn["end"] > turns[i + 1]["start"]:
            is_overlapping = True

        formatted_conversation.append({
            "turn_id": turn_id,
            "speaker_id": turn["speaker_id"],
            "start": turn["start"],
            "end": turn["end"],
            "text": turn["text"],
            "overlap": is_overlapping
        })

    return {
        "recording_id": recording_id,
        "conversation": formatted_conversation
    }


def transcribe(audio_path: Path, output_path: Path, diarize: bool = False, hf_token: str = None):
    print(f"\nLoading audio: {audio_path}")
    audio = whisperx.load_audio(str(audio_path))

    print(f"Loading WhisperX model ({MODEL_NAME}, {COMPUTE_TYPE})...")
    model = whisperx.load_model(
        MODEL_NAME,
        DEVICE,
        compute_type=COMPUTE_TYPE,
        language="en"
    )

    print("Running initial transcription...")
    result = model.transcribe(audio, batch_size=BATCH_SIZE)

    print("Loading alignment model...")
    align_model, metadata = whisperx.load_align_model(
        language_code=result["language"],
        device=DEVICE
    )

    print("Aligning word timestamps...")
    result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        DEVICE,
        return_char_alignments=False
    )
    del align_model

    # --------------------------------------------------
    # SPEAKER DIARIZATION
    # --------------------------------------------------
    if diarize:
        token = hf_token or load_env_token()
        if not token:
            raise RuntimeError(
                "Hugging Face token is required for diarization. "
                "Ensure 'HugginfaceToken' is saved in your .env file, set $env:HF_TOKEN, "
                "or pass --hf-token <token>."
            )

        print("Loading Pyannote Diarization Pipeline...")
        diarize_model = DiarizationPipeline(
            token=token,
            device=DEVICE
        )

        print("Performing speaker diarization...")
        diarize_segments = diarize_model(audio)

        print("Assigning speakers to words...")
        result = whisperx.assign_word_speakers(diarize_segments, result)
        del diarize_model

    # --------------------------------------------------
    # SAVE STRUCTURED CONVERSATION
    # --------------------------------------------------
    recording_id = audio_path.stem
    output_data = format_conversational_turns(result, recording_id=recording_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nCompleted successfully!")
    print(f"Output saved to: {output_path.resolve()}")
    print(f"Total conversational turns: {len(output_data['conversation'])}")

    del model
    del audio
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WhisperX Speaker Diarization & Transcription")
    parser.add_argument("--audio", type=Path, default=AUDIO_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--diarize", action="store_true", help="Enable speaker diarization")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face read token")
    args = parser.parse_args()

    if not args.audio.exists():
        raise FileNotFoundError(f"Audio file not found: {args.audio}")

    transcribe(args.audio, args.output, diarize=args.diarize, hf_token=args.hf_token)