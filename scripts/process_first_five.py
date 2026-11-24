import json
import sys
import re
from pathlib import Path
from datetime import datetime, timezone, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from fetch_meetings import get_access_token, find_recordings
from download_zoho_recording import download_one_recording

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INVENTORY_FILE = PROJECT_ROOT / "data" / "meetings_response.json"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "recordings"
REPORT_FILE = PROJECT_ROOT / "data" / "first_five_download_report.json"

IST = timezone(timedelta(hours=5, minutes=30))

def make_folder_name(recording, number):
    meeting_key = str(recording.get("meetingKey", "unknown"))
    timestamp = recording.get("startTimeinMs")

    if timestamp:
        dt = datetime.fromtimestamp(
            int(timestamp) / 1000,
            tz=timezone.utc
        ).astimezone(IST)
        date_part = dt.strftime("%Y-%m-%d_%H-%M-%S")
    else:
        date_part = "unknown_date"

    return f"{number:02d}_Meeting_{meeting_key}_{date_part}"

def main():
    if not INVENTORY_FILE.exists():
        raise FileNotFoundError(f"Inventory not found: {INVENTORY_FILE}")

    with INVENTORY_FILE.open("r", encoding="utf-8") as f:
        inventory = json.load(f)

    recordings = find_recordings(inventory)

    if len(recordings) < 5:
        raise RuntimeError(
            f"Expected at least 5 recordings, found {len(recordings)}"
        )

    selected = recordings[:5]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n========== FIRST FIVE RECORDINGS ==========")
    print(f"Total inventory records: {len(recordings)}")
    print(f"Selected for processing: {len(selected)}")

    print("\nAuthenticating with Zoho...")
    token = get_access_token()
    print("Authentication successful.")

    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_count": 5,
        "results": []
    }

    for number, recording in enumerate(selected, start=1):
        recording_id = recording.get("erecordingId") or recording.get("id")

        folder_name = make_folder_name(recording, number)
        output_dir = OUTPUT_ROOT / folder_name

        print("\n" + "=" * 65)
        print(f"RECORDING {number}/5")
        print(f"ID: {recording_id}")
        print(f"Folder: {output_dir}")
        print("=" * 65)

        try:
            if not recording_id:
                raise ValueError("Recording ID is missing")

            metadata = download_one_recording(
                recording=recording,
                token=token,
                output_dir=output_dir,
                recording_number=number
            )

            result = {
                "recording_number": number,
                "recording_id": recording_id,
                "folder": str(output_dir),
                "status": "success",
                "mp4": metadata.get("mp4"),
                "original_transcript": metadata.get("original_transcript")
            }

        except Exception as exc:
            print(f"[ERROR] Recording {number} failed: {exc}")

            result = {
                "recording_number": number,
                "recording_id": recording_id,
                "folder": str(output_dir),
                "status": "failed",
                "error": str(exc)
            }

        report["results"].append(result)

        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with REPORT_FILE.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=4, ensure_ascii=False)

    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    successful = sum(
        item["status"] == "success" for item in report["results"]
    )

    print("\n========== BATCH SUMMARY ==========")
    print(f"Selected: 5")
    print(f"Successful downloads: {successful}")
    print(f"Failed: {5 - successful}")
    print(f"Report: {REPORT_FILE}")

if __name__ == "__main__":
    main()
