from __future__ import annotations

import csv
import io
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class OCRLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]
    word_boxes: tuple[tuple[int, int, int, int], ...] = ()
    word_texts: tuple[str, ...] = ()
    word_confidences: tuple[float, ...] = ()


def resolve_tesseract(executable: str | None = None) -> str:
    if executable:
        candidate = Path(executable)
        if candidate.is_file():
            return str(candidate)
        resolved = shutil.which(executable)
        if resolved:
            return resolved
        raise FileNotFoundError(f"Tesseract executable not found: {executable}")

    resolved = shutil.which("tesseract")
    if resolved:
        return resolved
    fallback = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(
        "Tesseract was not found. Install it or add tesseract.exe to PATH."
    )


def parse_tsv_lines(tsv: str) -> list[OCRLine]:
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    required = {
        "level",
        "page_num",
        "block_num",
        "par_num",
        "line_num",
        "left",
        "top",
        "width",
        "height",
        "conf",
        "text",
    }
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Tesseract returned TSV with an unexpected header.")

    grouped: dict[
        tuple[str, str, str, str],
        list[tuple[int, int, int, int, str, float]],
    ] = {}
    for row in reader:
        if row["level"] != "5":
            continue
        text = row["text"].strip()
        if sum(character.isalpha() for character in text) < 2:
            continue
        try:
            confidence = float(row["conf"])
            left = int(row["left"])
            top = int(row["top"])
            width = int(row["width"])
            height = int(row["height"])
        except (TypeError, ValueError):
            continue
        if confidence < 0 or width <= 0 or height <= 0:
            continue

        key = (
            row["page_num"],
            row["block_num"],
            row["par_num"],
            row["line_num"],
        )
        grouped.setdefault(key, []).append(
            (left, top, width, height, text, confidence / 100.0)
        )

    lines = []
    for words in grouped.values():
        words.sort(key=lambda word: word[0])
        left = min(word[0] for word in words)
        top = min(word[1] for word in words)
        right = max(word[0] + word[2] for word in words)
        bottom = max(word[1] + word[3] for word in words)
        lines.append(OCRLine(
            text=" ".join(word[4] for word in words),
            confidence=sum(word[5] for word in words) / len(words),
            box=(left, top, right, bottom),
            word_boxes=tuple(
                (word[0], word[1], word[0] + word[2], word[1] + word[3])
                for word in words
            ),
            word_texts=tuple(word[4] for word in words),
            word_confidences=tuple(word[5] for word in words),
        ))

    return sorted(lines, key=lambda line: (line.box[1], line.box[0]))


class TesseractFrameOCR:
    def __init__(
        self,
        executable: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.executable = resolve_tesseract(executable)
        self.timeout_seconds = timeout_seconds

    def read_lines(self, frame: np.ndarray) -> list[OCRLine]:
        if frame.size == 0:
            raise ValueError("Cannot run Tesseract on an empty frame.")
        encoded_ok, encoded = cv2.imencode(".png", frame)
        if not encoded_ok:
            raise RuntimeError("Could not encode frame for Tesseract OCR.")

        result = subprocess.run(
            [
                self.executable,
                "stdin",
                "stdout",
                "--psm",
                "11",
                "tsv",
            ],
            input=encoded.tobytes(),
            capture_output=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if result.returncode != 0:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Tesseract OCR failed with exit code {result.returncode}: "
                f"{error or 'no error details'}"
            )

        tsv = result.stdout.decode("utf-8", errors="replace")
        return parse_tsv_lines(tsv)
