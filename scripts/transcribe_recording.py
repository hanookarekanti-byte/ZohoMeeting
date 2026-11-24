
import argparse
import json
import os
import shutil
import subprocess
import time
import wave

from pathlib import Path

# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Keep temporary files and Hugging Face cache on D: drive.
TEMP_DIR = PROJECT_DIR / "temp"
HF_CACHE_DIR = PROJECT_DIR / "hf_cache"

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["HF_XET_CACHE"] = str(HF_CACHE_DIR / "xet")
os.environ["XDG_CACHE_HOME"] = str(HF_CACHE_DIR)

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from faster_whisper import WhisperModel


# ==========================================================
# TRANSCRIPTION SETTINGS
# ==========================================================

MODEL_SIZE = "base"

MODEL_DIR = PROJECT_DIR / "models" / "faster-whisper-base"

DEVICE = "cpu"
COMPUTE_TYPE = "int8"

CPU_THREADS = 4

# Process audio in 5-minute chunks.
CHUNK_SECONDS = 300


# ==========================================================
# CHECK FFMPEG
# ==========================================================

def resolve_ffmpeg_path():
    candidates = []

    explicit = shutil.which("ffmpeg")
    if explicit:
        candidates.append(Path(explicit).resolve())

    search_roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages",
    ]

    for root in search_roots:
        if not root.exists():
            continue
        for match in root.rglob("ffmpeg.exe"):
            if match.is_file():
                candidates.append(match.resolve())

    seen = set()
    for candidate in candidates:
        normalized = str(candidate).lower()
        if normalized in seen:
            continue
        seen.add(normalized)

        if candidate.exists():
            path_value = str(candidate.parent)
            if path_value not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = path_value + os.pathsep + os.environ.get("PATH", "")
            return str(candidate)

    return None


def check_ffmpeg():
    ffmpeg_path = resolve_ffmpeg_path()

    if not ffmpeg_path:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and ensure ffmpeg.exe is on PATH."
        )

    print(f"[OK] FFmpeg found: {ffmpeg_path}")

    return ffmpeg_path


# ==========================================================
# EXTRACT AUDIO FROM MP4
# ==========================================================

def extract_audio(ffmpeg_path, video_path, audio_path):

    print("\n[1/4] Extracting audio from MP4...")

    audio_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_path)
    ]

    subprocess.run(command, check=True)

    if not audio_path.exists() or audio_path.stat().st_size == 0:
        raise RuntimeError("Audio extraction failed.")

    print(f"[OK] Audio saved: {audio_path}")


# ==========================================================
# SPLIT AUDIO INTO SMALL CHUNKS
# ==========================================================

def split_audio(ffmpeg_path, audio_path, chunks_dir):

    print("\n[2/4] Splitting audio into chunks...")

    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Remove old chunks from previous runs.
    for old_chunk in chunks_dir.glob("chunk_*.wav"):
        old_chunk.unlink()

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(audio_path),
        "-map", "0:a:0",
        "-f", "segment",
        "-segment_time", str(CHUNK_SECONDS),
        "-reset_timestamps", "1",
        "-segment_format", "wav",
        "-c:a", "pcm_s16le",
        str(chunks_dir / "chunk_%03d.wav")
    ]

    subprocess.run(command, check=True)

    chunks = sorted(chunks_dir.glob("chunk_*.wav"))

    if not chunks:
        raise RuntimeError("No audio chunks were generated.")

    print(f"[OK] Generated {len(chunks)} audio chunks.")

    for chunk in chunks:
        print(f"  - {chunk.name}")

    return chunks


# ==========================================================
# GET WAV DURATION WITHOUT LOADING AUDIO INTO MEMORY
# ==========================================================

def get_audio_duration(audio_path):

    with wave.open(str(audio_path), "rb") as audio:

        frames = audio.getnframes()
        sample_rate = audio.getframerate()

        if sample_rate == 0:
            raise RuntimeError("Invalid audio sample rate.")

        return frames / float(sample_rate)


# ==========================================================
# LOAD FASTER-WHISPER MODEL
# ==========================================================

def load_model():

    print("\n[3/4] Loading Faster-Whisper model...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Model: {MODEL_SIZE}")
    print(f"Model location: {MODEL_DIR}")
    print(f"Device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}")

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=str(MODEL_DIR),
        cpu_threads=CPU_THREADS,
        num_workers=1
    )

    print("[OK] Model loaded successfully.")

    return model


# ==========================================================
# TRANSCRIBE CHUNKS AND STREAM RESULTS INTO JSON
# ==========================================================

def transcribe_audio(model, chunks, output_path):

    print("\n[4/4] Transcribing audio chunks...")

    start_time = time.time()

    if not chunks:
        raise RuntimeError("No audio chunks available.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Calculate original recording duration from WAV headers.
    total_duration = sum(
        get_audio_duration(chunk)
        for chunk in chunks
    )

    # Get language information from the first chunk.
    first_segments, first_info = model.transcribe(
        str(chunks[0]),
        beam_size=1,
        vad_filter=True,
        word_timestamps=False,
        condition_on_previous_text=False
    )

    temporary_output = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    total_segments = 0
    first_record = True

    try:

        with temporary_output.open(
            "w",
            encoding="utf-8"
        ) as file:

            file.write("{\n")

            file.write('  "model": ')
            json.dump(MODEL_SIZE, file)

            file.write(',\n  "language": ')
            json.dump(first_info.language, file)

            file.write(',\n  "language_probability": ')
            json.dump(
                round(first_info.language_probability, 4),
                file
            )

            file.write(',\n  "duration_seconds": ')
            json.dump(round(total_duration, 3), file)

            file.write(',\n  "timestamp_type": "segment"')

            file.write(',\n  "chunk_seconds": ')
            json.dump(CHUNK_SECONDS, file)

            file.write(',\n  "segments": [\n')

            for chunk_index, chunk_path in enumerate(chunks):

                chunk_offset = chunk_index * CHUNK_SECONDS

                print(
                    f"\nProcessing chunk "
                    f"{chunk_index + 1}/{len(chunks)}: "
                    f"{chunk_path.name}"
                )

                # Reuse the first chunk's generator.
                if chunk_index == 0:

                    segments = first_segments

                else:

                    segments, info = model.transcribe(
                        str(chunk_path),
                        beam_size=1,
                        vad_filter=True,
                        word_timestamps=False,
                        condition_on_previous_text=False
                    )

                # Process one segment at a time.
                for segment in segments:

                    record = {
                        "id": total_segments + 1,
                        "chunk_index": chunk_index,
                        "start": round(
                            segment.start + chunk_offset, 3
                        ),
                        "end": round(
                            segment.end + chunk_offset, 3
                        ),
                        "text": segment.text.strip()
                    }

                    if not first_record:
                        file.write(",\n")

                    json.dump(
                        record,
                        file,
                        ensure_ascii=False
                    )

                    first_record = False
                    total_segments += 1

                    print(
                        f"[{record['start']:.2f}s - "
                        f"{record['end']:.2f}s] "
                        f"{record['text']}"
                    )

            elapsed = round(time.time() - start_time, 2)

            file.write("\n  ],\n")

            file.write('  "total_chunks": ')
            json.dump(len(chunks), file)

            file.write(',\n  "total_segments": ')
            json.dump(total_segments, file)

            file.write(',\n  "transcription_time_seconds": ')
            json.dump(elapsed, file)

            file.write(',\n  "status": "completed"')

            file.write("\n}\n")

        # Replace final output only after successful completion.
        os.replace(temporary_output, output_path)

    except Exception:

        if temporary_output.exists():
            temporary_output.unlink()

        raise

    print("\n===================================")
    print("TRANSCRIPTION COMPLETED")
    print("===================================")

    print(f"Model: {MODEL_SIZE}")
    print(f"Language: {first_info.language}")
    print(f"Duration: {total_duration:.2f} seconds")
    print(f"Chunks: {len(chunks)}")
    print(f"Segments: {total_segments}")
    print(f"Processing time: {elapsed} seconds")
    print(f"Transcript: {output_path}")


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Zoho Meeting video transcription pipeline"
    )

    parser.add_argument(
        "video",
        help="Full path to the original MP4 recording"
    )

    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video file not found: {video_path}"
        )

    if video_path.suffix.lower() != ".mp4":
        raise ValueError("Please provide an MP4 file.")

    # Prepare directories.
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    output_dir = video_path.parent

    audio_path = output_dir / "audio.wav"
    chunks_dir = output_dir / "audio_chunks"
    transcript_path = output_dir / "transcript.json"

    ffmpeg_path = check_ffmpeg()

    # Step 1: Extract audio.
    extract_audio(
        ffmpeg_path,
        video_path,
        audio_path
    )

    # Step 2: Split audio.
    chunks = split_audio(
        ffmpeg_path,
        audio_path,
        chunks_dir
    )

    # Step 3: Load model.
    model = load_model()

    # Step 4: Transcribe and save JSON.
    transcribe_audio(
        model,
        chunks,
        transcript_path
    )


if __name__ == "__main__":
    main()
