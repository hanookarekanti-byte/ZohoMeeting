import argparse
import json
from datetime import datetime, timezone

import config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run TalkNetUse input validation, segment selection, "
            "S3FD detection, face tracking, TalkNet speaker matching, "
            "participant-name OCR, and final transcript generation."
        )
    )
    parser.add_argument(
        "--start-time",
        default=None,
        help="Optional start time in seconds or HH:MM:SS format.",
    )
    parser.add_argument(
        "--end-time",
        default=None,
        help="Optional end time in seconds or HH:MM:SS format.",
    )
    parser.add_argument(
        "--tracker",
        choices=("iou", "sface"),
        default="iou",
        help=(
            "Stage 4 tracker: IoU/center-distance or SFace appearance "
            "matching. The default is iou."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report_path = config.REPORT_DIR / "pipeline_report.json"
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    pipeline_report = {
        "status": "RUNNING",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "video_path": str(config.VIDEO_PATH),
        "whisperx_json_path": str(config.WHISPERX_JSON_PATH),
        "selected_start_time": args.start_time,
        "selected_end_time": args.end_time,
        "tracker": args.tracker,
        "stages": [],
    }
    current_stage = "pipeline_initialization"

    def save_report():
        pipeline_report["updated_at"] = datetime.now(
            timezone.utc
        ).isoformat()
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(pipeline_report, file, indent=2, ensure_ascii=False)

    try:
        from stages.stage1_validate_input import validate_inputs
        from stages.stage2_select_segments import select_segments
        from stages.stage3_face_detection import run_face_detection

        print("=" * 65)
        print("TALKNETUSE PIPELINE")
        print("=" * 65)

        current_stage = "input_validation"
        print("\nSTAGE 1: INPUT VALIDATION")
        validation_report = validate_inputs()
        pipeline_report["stages"].append({
            "name": "input_validation",
            "status": validation_report["status"],
            "report_file": validation_report.get("report_path"),
        })
        save_report()

        if validation_report["status"] != "PASSED":
            raise RuntimeError(
                "Stage 1 failed. See "
                f"{validation_report.get('report_path', 'the validation report')}."
            )

        current_stage = "time_window_selection"
        print("\nSTAGE 2: TIME WINDOW SELECTION")
        selection_report = select_segments(
            start_time=args.start_time,
            end_time=args.end_time,
        )
        pipeline_report["stages"].append({
            "name": "time_window_selection",
            "status": "PASSED",
            "selected_segment_count": selection_report[
                "selected_segment_count"
            ],
            "report_file": selection_report.get("report_file"),
        })
        save_report()

        current_stage = "face_detection"
        print("\nSTAGE 3: S3FD FACE DETECTION")
        detection_report = run_face_detection(selection_report)
        pipeline_report["stages"].append({
            "name": "face_detection",
            "status": detection_report["status"],
            "processed_frame_count": detection_report.get(
                "processed_frame_count"
            ),
            "report_file": detection_report.get("report_file"),
        })
        save_report()

        if detection_report["status"] != "PASSED":
            raise RuntimeError("Stage 3 failed. See the Stage 3 report.")

        current_stage = "face_tracking"
        print(f"\nSTAGE 4: FACE TRACKING ({args.tracker.upper()})")
        if args.tracker == "iou":
            from stages.stage4_face_tracking import main as run_tracker

            tracking_report_path = (
                config.REPORT_DIR / "stage4_tracking_report.json"
            )
        else:
            from stages.stage4_face_tracking_sface import (
                main as run_tracker,
            )

            tracking_report_path = (
                config.REPORT_DIR / "stage4_sface_tracking_report.json"
            )

        run_tracker()
        pipeline_report["stages"].append({
            "name": "face_tracking",
            "status": "PASSED",
            "method": args.tracker,
            "report_file": str(tracking_report_path),
        })
        save_report()

        selected_start = float(
            selection_report["selected_start_seconds"]
        )
        selected_end = float(
            selection_report["selected_end_seconds"]
        )
        run_timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
        interval_id = (
            f"{selected_start:.3f}_{selected_end:.3f}"
            .replace(".", "p")
        )
        run_id = f"{interval_id}_{run_timestamp}"

        current_stage = "talknet_speaker_matching"
        print("\nSTAGE 5: TALKNET SPEAKER MATCHING")
        from stages.stage5_talknet_inference import run_talknet

        talknet_report_path = run_talknet(
            config.VIDEO_PATH,
            selected_start,
            selected_end,
            run_id,
        )
        pipeline_report["stages"].append({
            "name": "talknet_speaker_matching",
            "status": "PASSED",
            "report_file": str(talknet_report_path),
        })
        save_report()

        current_stage = "participant_name_ocr"
        print("\nSTAGE 6: PARTICIPANT-NAME OCR")
        from extract_participant_names import extract_participant_names
        from stages.stage6_build_final_transcript import (
            segment_track_ocr_targets,
        )

        selected_segments_path = (
            config.OUTPUT_DIR / "working" / "selected_segments.json"
        )
        with open(selected_segments_path, "r", encoding="utf-8-sig") as file:
            selected_segments = json.load(file)
        with open(talknet_report_path, "r", encoding="utf-8-sig") as file:
            talknet_report = json.load(file)
        track_ids_by_time = segment_track_ocr_targets(
            selected_segments,
            talknet_report["frames"],
        )
        segment_sample_times = list(track_ids_by_time)
        candidate_track_ids = {
            track_id
            for candidate_ids in track_ids_by_time.values()
            for track_id in candidate_ids
        }

        participant_names_path = extract_participant_names(
            video_path=config.VIDEO_PATH,
            start_seconds=selected_start,
            end_seconds=selected_end,
            talknet_report_path=talknet_report_path,
            track_ids=candidate_track_ids,
            sample_times=segment_sample_times,
            track_ids_by_time=track_ids_by_time,
        )
        pipeline_report["stages"].append({
            "name": "participant_name_ocr",
            "status": "PASSED",
            "candidate_track_count": len(candidate_track_ids),
            "output_file": str(participant_names_path),
        })
        save_report()

        current_stage = "final_transcript"
        print("\nSTAGE 7: FINAL TRANSCRIPT")
        from stages.stage6_build_final_transcript import (
            write_final_transcript,
        )

        transcript_path, transcript_report_path = write_final_transcript(
            config.OUTPUT_DIR / "working" / "selected_segments.json",
            talknet_report_path,
            participant_names_path,
        )
        pipeline_report["stages"].append({
            "name": "final_transcript",
            "status": "PASSED",
            "output_file": str(transcript_path),
            "report_file": str(transcript_report_path),
        })

        pipeline_report["status"] = "PASSED"
        pipeline_report["finished_at"] = datetime.now(
            timezone.utc
        ).isoformat()
        save_report()

        print("\nALL PIPELINE STAGES COMPLETED")
        print(f"Final transcript: {transcript_path}")
        print(f"Pipeline report: {report_path}")

    except Exception as exc:
        pipeline_report["status"] = "FAILED"
        pipeline_report["failed_stage"] = current_stage
        pipeline_report["error"] = f"{type(exc).__name__}: {exc}"
        pipeline_report["finished_at"] = datetime.now(
            timezone.utc
        ).isoformat()
        save_report()
        raise


if __name__ == "__main__":
    main()
