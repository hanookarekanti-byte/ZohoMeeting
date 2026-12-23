import json
from pathlib import Path

VIDEO_PATH = Path("input/meeting.mp4")

WHISPERX_PATH = Path(
    r"D:\BlockTxm_MultiMeeting\data\recordings\webcamevideoFolder\whisperx_output\segments.json"
)

OUTPUT_PATH = Path("output/diarization/segments_first_10min.json")

TEST_DURATION = 600.0


def main():
    print("\n========== STAGE 1: INPUT VALIDATION ==========\n")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    if not WHISPERX_PATH.exists():
        raise FileNotFoundError(
            f"WhisperX JSON not found: {WHISPERX_PATH}"
        )

    with open(WHISPERX_PATH, "r", encoding="utf-8-sig") as f:
        segments = json.load(f)

    if not isinstance(segments, list):
        raise ValueError("WhisperX JSON must contain a list of segments.")

    required_fields = {"start", "end", "speaker_id", "text"}

    for index, segment in enumerate(segments):
        missing = required_fields - segment.keys()

        if missing:
            raise ValueError(
                f"Segment {index} is missing fields: {sorted(missing)}"
            )

    selected = [
        segment.copy()
        for segment in segments
        if 0 <= float(segment["start"]) < TEST_DURATION
        and float(segment["end"]) > 0
    ]

    if not selected:
        raise ValueError("No WhisperX segments found in the test window.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)

    speaker_ids = sorted({
        segment["speaker_id"]
        for segment in selected
    })

    print("Video:", VIDEO_PATH.resolve())
    print("WhisperX source:", WHISPERX_PATH)
    print("Output:", OUTPUT_PATH.resolve())
    print("Total original segments:", len(segments))
    print("Selected segments:", len(selected))
    print("Speaker IDs:", speaker_ids)
    print("First segment:", selected[0])
    print("Last segment start:", selected[-1]["start"])
    print("Last segment end:", selected[-1]["end"])

    print("\nSTAGE 1 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
