from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable
import wave


DEFAULT_VOICE_MODEL = "pyannote/speaker-diarization-community-1:embedding"
DEFAULT_VOICE_MODEL_REPOSITORY = "pyannote/speaker-diarization-community-1"
DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent / "voice_profiles.local.json"
DEFAULT_MATCH_THRESHOLD = 0.9
DEFAULT_MATCH_MARGIN = 0.1
MIN_ENROLLMENT_CONFIDENCE = 0.9
MIN_SPEECH_SECONDS = 3.0
EMBEDDING_CHUNK_SECONDS = 8.0
MAX_EMBEDDING_CHUNKS = 8
PROFILE_SCHEMA_VERSION = 2
SUPPORTED_PROFILE_SCHEMA_VERSIONS = {1, PROFILE_SCHEMA_VERSION}


@dataclass(frozen=True)
class VoiceMatch:
    status: str
    speaker_name: str | None = None
    similarity: float | None = None
    margin: float | None = None
    candidate_name: str | None = None
    provisional_id: str | None = None
    candidate_provisional_id: str | None = None


def _normalized_vector(embedding: Any) -> tuple[float, ...]:
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    if not isinstance(embedding, (list, tuple)) or not embedding:
        raise ValueError("Voice embedding must be a non-empty numeric vector.")
    if embedding and isinstance(embedding[0], (list, tuple)):
        if len(embedding) != 1:
            raise ValueError("Expected one voice embedding vector.")
        embedding = embedding[0]
    try:
        vector = tuple(float(value) for value in embedding)
    except (TypeError, ValueError) as exc:
        raise ValueError("Voice embedding contains a non-numeric value.") from exc
    if any(not math.isfinite(value) for value in vector):
        raise ValueError("Voice embedding contains a non-finite value.")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0:
        raise ValueError("Voice embedding must have a non-zero norm.")
    return tuple(value / norm for value in vector)


class VoiceProfileStore:
    def __init__(
        self,
        path: Path = DEFAULT_PROFILE_PATH,
        model_id: str = DEFAULT_VOICE_MODEL,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        match_margin: float = DEFAULT_MATCH_MARGIN,
    ) -> None:
        if not model_id.strip():
            raise ValueError("Voice embedding model ID cannot be blank.")
        if not 0.0 < match_threshold <= 1.0:
            raise ValueError("Voice match threshold must be between 0 and 1.")
        if not 0.0 <= match_margin <= 1.0:
            raise ValueError("Voice match margin must be between 0 and 1.")
        self.path = Path(path)
        self.model_id = model_id
        self.match_threshold = match_threshold
        self.match_margin = match_margin
        self._profiles: dict[str, dict[str, Any]] = {}
        self._provisional_profiles: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            content = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid voice profile JSON: {self.path}") from exc
        if not isinstance(content, dict):
            raise ValueError(f"Voice profile file must contain an object: {self.path}")
        if content.get("schema_version") not in SUPPORTED_PROFILE_SCHEMA_VERSIONS:
            raise ValueError("Unsupported voice profile schema version.")
        if content.get("model_id") != self.model_id:
            raise ValueError(
                "Voice profile model does not match the requested model. "
                "Use the original model or a separate profile file."
            )
        profiles = content.get("profiles")
        if not isinstance(profiles, list):
            raise ValueError("Voice profile file must contain a profiles list.")
        for profile in profiles:
            if not isinstance(profile, dict):
                raise ValueError("Each voice profile must be an object.")
            name = profile.get("speaker_name")
            if not isinstance(name, str) or not name.strip() or name in self._profiles:
                raise ValueError("Voice profiles must have unique non-empty names.")
            vector = _normalized_vector(profile.get("embedding"))
            count = profile.get("observations")
            if not isinstance(count, int) or count < 1:
                raise ValueError(f"Invalid observation count for voice profile {name}.")
            self._profiles[name] = {
                "embedding": vector,
                "observations": count,
                "enrollment_source": profile.get(
                    "enrollment_source",
                    "verified_camera_match",
                ),
            }
        provisional_profiles = content.get("provisional_profiles", [])
        if not isinstance(provisional_profiles, list):
            raise ValueError("Provisional voice profiles must contain a list.")
        for profile in provisional_profiles:
            if not isinstance(profile, dict):
                raise ValueError("Each provisional voice profile must be an object.")
            provisional_id = profile.get("provisional_id")
            if (
                not isinstance(provisional_id, str)
                or not provisional_id.strip()
                or provisional_id in self._provisional_profiles
            ):
                raise ValueError(
                    "Provisional voice profiles must have unique non-empty IDs."
                )
            vector = _normalized_vector(profile.get("embedding"))
            count = profile.get("observations")
            if not isinstance(count, int) or count < 1:
                raise ValueError(
                    f"Invalid observation count for provisional profile "
                    f"{provisional_id}."
                )
            self._provisional_profiles[provisional_id] = {
                "embedding": vector,
                "observations": count,
            }

    def match(
        self,
        embedding: Any,
        *,
        include_provisional: bool = True,
    ) -> VoiceMatch:
        vector = _normalized_vector(embedding)
        if not self._profiles and (
            not include_provisional or not self._provisional_profiles
        ):
            return VoiceMatch(status="no_profiles")

        scores: list[tuple[float, str, bool]] = []
        for name, profile in self._profiles.items():
            known = profile["embedding"]
            if len(known) != len(vector):
                raise ValueError(
                    "Voice profile dimensions do not match the current model output."
                )
            scores.append((
                sum(left * right for left, right in zip(vector, known)),
                name,
                False,
            ))
        if include_provisional:
            for provisional_id, profile in self._provisional_profiles.items():
                known = profile["embedding"]
                if len(known) != len(vector):
                    raise ValueError(
                        "Voice profile dimensions do not match the current model output."
                    )
                scores.append((
                    sum(left * right for left, right in zip(vector, known)),
                    provisional_id,
                    True,
                ))
        scores.sort(reverse=True)
        best_score, best_profile, is_provisional = scores[0]
        margin = best_score - scores[1][0] if len(scores) > 1 else 1.0
        if best_score < self.match_threshold:
            return VoiceMatch(
                status="below_threshold",
                similarity=best_score,
                margin=margin,
                candidate_name=None if is_provisional else best_profile,
                candidate_provisional_id=(
                    best_profile if is_provisional else None
                ),
            )
        if margin < self.match_margin:
            return VoiceMatch(
                status="ambiguous",
                similarity=best_score,
                margin=margin,
                candidate_name=None if is_provisional else best_profile,
                candidate_provisional_id=(
                    best_profile if is_provisional else None
                ),
            )
        if is_provisional:
            return VoiceMatch(
                status="matched_provisional",
                similarity=best_score,
                margin=margin,
                provisional_id=best_profile,
            )
        return VoiceMatch(
            status="matched",
            speaker_name=best_profile,
            similarity=best_score,
            margin=margin,
        )

    def enroll_verified(
        self,
        speaker_name: str,
        embedding: Any,
        *,
        source: str,
        confidence: float,
    ) -> None:
        if source not in {
            "verified_camera_match",
            "verified_visual_match",
            "user_confirmed",
        }:
            raise ValueError(
                "Voice enrollment requires verified meeting evidence or an "
                "explicit user confirmation."
            )
        if not isinstance(speaker_name, str) or not speaker_name.strip():
            raise ValueError("Voice profile name cannot be blank.")
        if speaker_name.startswith("Tile_"):
            raise ValueError("Unresolved tile labels cannot be voice profile names.")
        if not math.isfinite(confidence) or confidence < MIN_ENROLLMENT_CONFIDENCE:
            raise ValueError(
                f"Camera/name confidence must be at least "
                f"{MIN_ENROLLMENT_CONFIDENCE:.2f} to enroll a voice."
            )

        vector = _normalized_vector(embedding)
        existing = self._profiles.get(speaker_name)
        self._profiles[speaker_name] = self._updated_profile(
            existing,
            vector,
            source,
        )
        self._save()

    def enroll_provisional(self, provisional_id: str, embedding: Any) -> None:
        if not isinstance(provisional_id, str) or not provisional_id.strip():
            raise ValueError("Provisional voice ID cannot be blank.")
        if provisional_id in self._profiles:
            raise ValueError(
                "A provisional voice ID cannot replace a named voice profile."
            )
        vector = _normalized_vector(embedding)
        existing = self._provisional_profiles.get(provisional_id)
        if existing is not None:
            previous = existing["embedding"]
            if len(previous) != len(vector):
                raise ValueError(
                    "Voice profile dimensions do not match the current model output."
                )
            weight = min(existing["observations"], 10)
            vector = _normalized_vector([
                old * weight + new
                for old, new in zip(previous, vector)
            ])
            observations = existing["observations"] + 1
        else:
            observations = 1
        self._provisional_profiles[provisional_id] = {
            "embedding": vector,
            "observations": observations,
        }
        self._save()

    def promote_provisional(
        self,
        provisional_id: str,
        speaker_name: str,
        embedding: Any,
        *,
        source: str,
        confidence: float,
    ) -> None:
        existing_provisional = self._provisional_profiles.get(provisional_id)
        if existing_provisional is None:
            raise ValueError(f"Unknown provisional voice ID: {provisional_id}")
        if source not in {
            "verified_camera_match",
            "verified_visual_match",
            "user_confirmed",
        }:
            raise ValueError(
                "Voice enrollment requires verified meeting evidence or an "
                "explicit user confirmation."
            )
        if not isinstance(speaker_name, str) or not speaker_name.strip():
            raise ValueError("Voice profile name cannot be blank.")
        if speaker_name.startswith("Tile_"):
            raise ValueError("Unresolved tile labels cannot be voice profile names.")
        if not math.isfinite(confidence) or confidence < MIN_ENROLLMENT_CONFIDENCE:
            raise ValueError(
                f"Camera/name confidence must be at least "
                f"{MIN_ENROLLMENT_CONFIDENCE:.2f} to enroll a voice."
            )

        vector = _normalized_vector(embedding)
        previous = existing_provisional["embedding"]
        if len(previous) != len(vector):
            raise ValueError(
                "Voice profile dimensions do not match the current model output."
            )
        weight = min(existing_provisional["observations"], 10)
        vector = _normalized_vector([
            old * weight + new
            for old, new in zip(previous, vector)
        ])
        existing_named = self._profiles.get(speaker_name)
        self._profiles[speaker_name] = self._updated_profile(
            existing_named,
            vector,
            source,
        )
        del self._provisional_profiles[provisional_id]
        self._save()

    @staticmethod
    def _updated_profile(
        existing: dict[str, Any] | None,
        vector: tuple[float, ...],
        source: str,
    ) -> dict[str, Any]:
        if existing is None:
            return {
                "embedding": vector,
                "observations": 1,
                "enrollment_source": source,
            }
        previous = existing["embedding"]
        if len(previous) != len(vector):
            raise ValueError(
                "Voice profile dimensions do not match the current model output."
            )
        weight = min(existing["observations"], 10)
        return {
            "embedding": _normalized_vector([
                old * weight + new
                for old, new in zip(previous, vector)
            ]),
            "observations": existing["observations"] + 1,
            "enrollment_source": source,
        }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "model_id": self.model_id,
            "profiles": [
                {
                    "speaker_name": name,
                    "embedding": list(profile["embedding"]),
                    "observations": profile["observations"],
                    "enrollment_source": profile["enrollment_source"],
                }
                for name, profile in sorted(self._profiles.items())
            ],
            "provisional_profiles": [
                {
                    "provisional_id": provisional_id,
                    "embedding": list(profile["embedding"]),
                    "observations": profile["observations"],
                }
                for provisional_id, profile
                in sorted(self._provisional_profiles.items())
            ],
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(content, temporary, ensure_ascii=False, indent=2)
                temporary.write("\n")
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def collect_speech_intervals(
    diarization: dict[str, Any],
    windows: list[dict[str, Any]] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    allowed_windows: list[tuple[float, float]] | None = None
    if windows is not None:
        allowed_windows = []
        for window in windows:
            start = float(window["start_seconds"])
            end = float(window["end_seconds"])
            if end > start:
                allowed_windows.append((start, end))

    by_speaker: dict[str, list[tuple[float, float]]] = {}
    for turn in diarization.get("turns", []):
        if turn.get("overlap"):
            continue
        speaker_id = str(turn["speaker_id"])
        intervals = by_speaker.setdefault(speaker_id, [])
        for word in turn.get("words", []):
            start = float(word["start"])
            end = float(word["end"])
            if end <= start:
                continue
            if allowed_windows is None:
                intervals.append((start, end))
                continue
            for window_start, window_end in allowed_windows:
                clipped_start = max(start, window_start)
                clipped_end = min(end, window_end)
                if clipped_end > clipped_start:
                    intervals.append((clipped_start, clipped_end))

    merged: dict[str, list[tuple[float, float]]] = {}
    for speaker_id, intervals in by_speaker.items():
        combined: list[tuple[float, float]] = []
        for start, end in sorted(intervals):
            if combined and start - combined[-1][1] <= 0.35:
                previous_start, previous_end = combined[-1]
                combined[-1] = (previous_start, max(previous_end, end))
            else:
                combined.append((start, end))
        merged[speaker_id] = combined
    return merged


def _load_pyannote_embedder(model_id: str) -> Any:
    try:
        import torch
        from huggingface_hub.errors import GatedRepoError
        from pyannote.audio.pipelines.speaker_verification import (
            PretrainedSpeakerEmbedding,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Voice embeddings require pyannote-audio and PyTorch in the active "
            "Python environment."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = os.environ.get("HF_HOME")
    token = os.environ.get("HF_TOKEN")
    if model_id == DEFAULT_VOICE_MODEL:
        local_checkpoint = _find_cached_embedding_checkpoint()
        if local_checkpoint is None:
            raise FileNotFoundError(
                "The local Pyannote embedding checkpoint was not found. "
                "Accept access to pyannote/speaker-diarization-community-1 "
                "and authenticate/download it, or pass an accessible "
                "--voice-model."
            )
        model_id = str(local_checkpoint)
    try:
        return PretrainedSpeakerEmbedding(
            model_id,
            device=device,
            token=token,
            cache_dir=cache_dir,
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            "Hugging Face denied access to the voice model. Accept its model "
            "conditions and set HF_TOKEN locally, or use a cached checkpoint."
        ) from exc


def _find_cached_embedding_checkpoint() -> Path | None:
    cache_dir = os.environ.get("HF_HOME")
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or (
            str(Path(cache_dir) / "hub")
            if cache_dir
            else str(Path.home() / ".cache" / "huggingface" / "hub")
        )
    )
    snapshots = (
        cache_root
        / "models--pyannote--speaker-diarization-community-1"
        / "snapshots"
    )
    if not snapshots.is_dir():
        return None
    checkpoints = sorted(
        (
            path / "embedding" / "pytorch_model.bin"
            for path in snapshots.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.stat().st_mtime_ns if path.is_file() else 0,
        reverse=True,
    )
    return next(
        (path for path in checkpoints if path.is_file()),
        None,
    )


def _read_mono_pcm16(path: Path, expected_rate: int) -> Any:
    import numpy as np

    with wave.open(str(path), "rb") as audio_file:
        if (
            audio_file.getnchannels() != 1
            or audio_file.getsampwidth() != 2
            or audio_file.getframerate() != expected_rate
        ):
            raise RuntimeError("FFmpeg produced audio with an unexpected format.")
        return (
            np.frombuffer(audio_file.readframes(audio_file.getnframes()), dtype="<i2")
            .astype(np.float32)
            / 32768.0
        )


def _extract_audio(
    video_path: Path,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int,
) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError(
            "ffmpeg is required to extract audio for local voice embeddings."
        )
    if end_seconds <= start_seconds:
        raise ValueError("Voice embedding audio interval is empty.")

    with tempfile.TemporaryDirectory(prefix="meeting-voice-id-") as directory:
        wav_path = Path(directory) / "speech.wav"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_seconds:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{end_seconds - start_seconds:.3f}",
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or "no diagnostic output"
            raise RuntimeError(f"ffmpeg audio extraction failed: {detail}")
        if not wav_path.is_file():
            raise RuntimeError("ffmpeg did not create the voice-analysis WAV.")
        return _read_mono_pcm16(wav_path, sample_rate)


def compute_speaker_embeddings(
    video_path: Path,
    diarization: dict[str, Any],
    *,
    windows: list[dict[str, Any]] | None = None,
    model_id: str = DEFAULT_VOICE_MODEL,
    embedder: Callable[[Any], Any] | None = None,
    min_speech_seconds: float = MIN_SPEECH_SECONDS,
    chunk_seconds: float = EMBEDDING_CHUNK_SECONDS,
) -> tuple[dict[str, list[float]], dict[str, dict[str, Any]]]:
    if (
        not math.isfinite(min_speech_seconds)
        or not math.isfinite(chunk_seconds)
        or min_speech_seconds <= 0
        or chunk_seconds < min_speech_seconds
    ):
        raise ValueError("Embedding chunks must be at least the minimum speech length.")
    intervals = collect_speech_intervals(diarization, windows)
    non_empty = [segment for segments in intervals.values() for segment in segments]
    if not non_empty:
        return {}, {}
    audio_start = min(start for start, _ in non_empty)
    audio_end = max(end for _, end in non_empty)

    if embedder is None:
        if model_id == DEFAULT_VOICE_MODEL:
            print(
                "Loading the cached local Pyannote voice embedding model; "
                "initial startup may take a few minutes."
            )
        else:
            print(
                f"Loading Pyannote voice model {model_id}; "
                "first use may download model files."
            )
        embedder = _load_pyannote_embedder(model_id)
    sample_rate = int(embedder.sample_rate)
    if sample_rate <= 0:
        raise ValueError("Voice embedding model has an invalid sample rate.")
    import numpy as np
    import torch

    extraction_windows = []
    if windows is None:
        extraction_windows = [(audio_start, audio_end)]
    else:
        for window in windows:
            start = max(audio_start, float(window["start_seconds"]))
            end = min(audio_end, float(window["end_seconds"]))
            if end > start:
                extraction_windows.append((start, end))
        extraction_windows.sort()
        merged_windows: list[tuple[float, float]] = []
        for start, end in extraction_windows:
            if merged_windows and start <= merged_windows[-1][1]:
                previous_start, previous_end = merged_windows[-1]
                merged_windows[-1] = (previous_start, max(previous_end, end))
            else:
                merged_windows.append((start, end))
        extraction_windows = merged_windows

    audio_parts = []
    audio_offsets = []
    next_offset = 0
    for window_start, window_end in extraction_windows:
        part = _extract_audio(
            Path(video_path),
            window_start,
            window_end,
            sample_rate,
        )
        audio_parts.append(part)
        audio_offsets.append((window_start, window_end, next_offset))
        next_offset += len(part)
    if not audio_parts:
        return {}, {}
    print(
        f"Extracted audio from {len(audio_parts)} analyzed speech window(s) "
        "for local voice embeddings."
    )
    audio = np.concatenate(audio_parts)

    embeddings: dict[str, list[float]] = {}
    evidence: dict[str, dict[str, Any]] = {}
    chunk_samples = round(chunk_seconds * sample_rate)
    minimum_samples = round(min_speech_seconds * sample_rate)
    for speaker_id, speaker_intervals in intervals.items():
        speech = []
        for start, end in speaker_intervals:
            for window_start, window_end, audio_offset in audio_offsets:
                clipped_start = max(start, window_start)
                clipped_end = min(end, window_end)
                if clipped_end <= clipped_start:
                    continue
                first_sample = audio_offset + round(
                    (clipped_start - window_start) * sample_rate
                )
                last_sample = audio_offset + round(
                    (clipped_end - window_start) * sample_rate
                )
                speech.append(audio[first_sample:last_sample])
        speech = [part for part in speech if len(part)]
        if not speech:
            continue
        concatenated = np.concatenate(speech)
        duration = len(concatenated) / sample_rate
        chunks = [
            concatenated[offset:offset + chunk_samples]
            for offset in range(0, len(concatenated), chunk_samples)
        ]
        chunks = [
            chunk for chunk in chunks
            if len(chunk) >= minimum_samples
        ][:MAX_EMBEDDING_CHUNKS]
        if duration < min_speech_seconds or not chunks:
            evidence[speaker_id] = {
                "status": "insufficient_speech",
                "speech_seconds": round(duration, 3),
                "embedding_chunks": 0,
            }
            continue

        vectors = []
        for chunk in chunks:
            waveform = torch.from_numpy(chunk.copy()).float().reshape(1, 1, -1)
            output = embedder(waveform)
            if hasattr(output, "detach"):
                output = output.detach().cpu().tolist()
            elif hasattr(output, "tolist"):
                output = output.tolist()
            if not isinstance(output, list) or not output:
                raise ValueError("Voice embedding model returned no vectors.")
            vector = output[0] if isinstance(output[0], list) else output
            vectors.append(_normalized_vector(vector))

        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise ValueError("Voice embedding model returned inconsistent dimensions.")
        averaged = _normalized_vector([
            sum(vector[index] for vector in vectors) / len(vectors)
            for index in range(dimension)
        ])
        embeddings[speaker_id] = list(averaged)
        evidence[speaker_id] = {
            "status": "embedded",
            "speech_seconds": round(duration, 3),
            "embedding_chunks": len(vectors),
        }
    return embeddings, evidence
