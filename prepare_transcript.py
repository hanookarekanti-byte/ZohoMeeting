import json
from pathlib import Path
from collections import Counter

SOURCE = Path(
    r"D:\Hanook\ZohoMeeting\processed_output\recording_001\transcripts\final_transcript.json"
)

OUTPUT = Path(
    r"D:\Hanook\ZohoMeeting\processed_output\recording_001\transcripts\searchable_passages.json"
)

MAX_DURATION = 45.0
MAX_WORDS = 100
MAX_GAP = 8.0


def word_count(turn):
    return len(turn.get("text", "").split())


def build_passage(turns, passage_number):
    speakers = list(dict.fromkeys(
        turn["speaker_id"]
        for turn in turns
        if turn.get("speaker_id")
    ))

    return {
        "passage_id": f"PASSAGE_{passage_number:04d}",
        "start": turns[0]["start"],
        "end": turns[-1]["end"],
        "duration": round(turns[-1]["end"] - turns[0]["start"], 3),
        "speaker_ids": speakers,
        "turn_ids": [turn["turn_id"] for turn in turns],
        "word_count": sum(word_count(turn) for turn in turns),
        "text": " ".join(
            turn.get("text", "").strip()
            for turn in turns
            if turn.get("text", "").strip()
        ),
        "turns": turns,
    }


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Transcript not found: {SOURCE}")

    with SOURCE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    conversation = data.get("conversation", [])

    if not conversation:
        raise ValueError("No conversation turns found.")

    conversation.sort(key=lambda x: (x["start"], x["end"]))

    passages = []
    current = []

    for turn in conversation:
        if not turn.get("text", "").strip():
            continue

        if not current:
            current.append(turn)
            continue

        current_start = current[0]["start"]
        current_end = current[-1]["end"]

        duration = turn["end"] - current_start
        words = sum(word_count(item) for item in current)
        gap = turn["start"] - current_end

        should_split = (
            duration > MAX_DURATION
            or words + word_count(turn) > MAX_WORDS
            or gap > MAX_GAP
        )

        if should_split:
            passages.append(
                build_passage(current, len(passages) + 1)
            )
            current = [turn]
        else:
            current.append(turn)

    if current:
        passages.append(
            build_passage(current, len(passages) + 1)
        )

    output_data = {
        "recording_id": data.get("recording_id"),
        "duration_seconds": data.get("duration_seconds"),
        "source_transcript": str(SOURCE),
        "preparation": {
            "max_duration_seconds": MAX_DURATION,
            "max_words": MAX_WORDS,
            "max_gap_seconds": MAX_GAP,
            "overlap": False,
        },
        "total_source_turns": len(conversation),
        "total_passages": len(passages),
        "passages": passages,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print("\n===== TRANSCRIPT PREPARATION COMPLETED =====")
    print("Source turns:", len(conversation))
    print("Searchable passages:", len(passages))
    print("Total words:", sum(p["word_count"] for p in passages))
    print("Unique speakers:", len(data.get("speaker_ids", [])))
    print("Output:", OUTPUT)

    print("\n===== FIRST THREE PASSAGES =====")

    for passage in passages[:3]:
        print("\n", passage["passage_id"])
        print("Time:", passage["start"], "-", passage["end"])
        print("Speakers:", passage["speaker_ids"])
        print("Words:", passage["word_count"])
        print("Text:", passage["text"][:500])


if __name__ == "__main__":
    main()
