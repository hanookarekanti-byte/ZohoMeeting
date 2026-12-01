"""Read-only inspection helper. Does not modify any pipeline file.

Everything is discovered automatically, nothing is hardcoded:
  * run folder  -> the most recently modified diarization/run_* folder that
                   contains talknet_predictions.json and speaker_timestamps.json
  * video       -> the "video" path stored in that run's speaker_timestamps.json
  * frame times -> the midpoint of every turn still "Unknown" in that run's
                   diarization_named_with_evidence.json

Each saved frame shows every TalkNet face box labelled
    T<track_id> | <raw_score> | <mapped tile name or UNNAMED>

Run from the project folder with .venv-talknet active:
    python inspect_run_tracks.py
Optional overrides: --run-dir, --video, --times 14 20
"""
import argparse
import json
from pathlib import Path

import cv2

REQUIRED = ("talknet_predictions.json", "speaker_timestamps.json")


def latest_run_dir(base: Path) -> Path:
    candidates = [d for d in base.glob("run_*")
                  if d.is_dir() and all((d / f).exists() for f in REQUIRED)]
    if not candidates:
        raise SystemExit(f"No run_* folder with {REQUIRED} under {base}")
    return max(candidates, key=lambda d: max((d / f).stat().st_mtime
                                             for f in REQUIRED))


def unknown_turn_times(run_dir: Path, limit: int = 12):
    path = run_dir / "diarization_named_with_evidence.json"
    if not path.exists():
        return []
    turns = json.loads(path.read_text(encoding="utf-8"))
    times = [round((t["start"] + t["end"]) / 2, 1) for t in turns
             if t.get("speaker_name") in (None, "", "Unknown")]
    return times[:limit]


def name_for(track_id, t, ts):
    for item in ts.get("speaker_intervals", []):
        if item["track_id"] == track_id and item["start"] <= t <= item["end"]:
            return item["speaker_name"]
    return "UNNAMED"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--video", type=Path, default=None)
    p.add_argument("--times", type=float, nargs="+", default=None)
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    run_dir = args.run_dir or latest_run_dir(here / "diarization")
    print(f"Using run folder: {run_dir}")

    ts = json.loads((run_dir / "speaker_timestamps.json").read_text("utf-8"))
    preds = json.loads((run_dir / "talknet_predictions.json").read_text("utf-8"))
    video = args.video or Path(ts["video"])
    print(f"Using video: {video}")

    times = args.times or unknown_turn_times(run_dir) or [5, 14, 20]
    print(f"Frame times: {times}")

    frames = {int(f["frame_number"]): f for f in preds["frames"]}
    out_dir = run_dir / "inspection"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video} (use --video)")
    fps = cap.get(cv2.CAP_PROP_FPS)

    for t in times:
        target = round(t * fps)
        nearest = min(frames, key=lambda n: abs(n - target), default=None)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, img = cap.read()
        if not ok:
            print(f"Could not read frame at {t}s")
            continue
        if nearest is None or abs(nearest - target) > 3:
            print(f"{t}s: no TalkNet prediction within 3 frames; no boxes drawn")
        else:
            for face in frames[nearest].get("faces", []):
                x1, y1, x2, y2 = (int(face[k]) for k in ("x1", "y1", "x2", "y2"))
                score = float(face["raw_score"])
                color = (0, 220, 0) if score >= 0 else (0, 0, 220)
                label = (f"T{face['track_id']} | {score:.2f} | "
                         f"{name_for(face['track_id'], t, ts)}")
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, label, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.putText(img, f"t={t}s", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        path = out_dir / f"frame_{t:06.1f}s.jpg"
        cv2.imwrite(str(path), img)
        print(f"Saved: {path}")
    cap.release()


if __name__ == "__main__":
    main()