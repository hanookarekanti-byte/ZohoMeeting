import argparse
import json

from stages.stage1_validate_input import validate_inputs
from stages.stage2_select_segments import select_segments
from stages.stage3_face_detection import run_face_detection


def parse_args():

    parser = argparse.ArgumentParser(
        description="TalkNet + WhisperX integration"
    )

    parser.add_argument(
        "--start-time",
        type=str,
        default=None
    )

    parser.add_argument(
        "--end-time",
        type=str,
        default=None
    )

    return parser.parse_args()


def main():

    args = parse_args()

    print("=" * 60)
    print("TALKNET + WHISPERX INTEGRATION")
    print("=" * 60)

    # -----------------------------------------------------
    # STAGE 1: INPUT VALIDATION
    # -----------------------------------------------------

    print("\nSTAGE 1: INPUT VALIDATION")

    validation_report = validate_inputs()

    if validation_report["status"] != "PASSED":

        print(json.dumps(validation_report, indent=4))

        raise SystemExit("Stage 1 failed.")

    print("\nSTAGE 1: PASSED")

    # -----------------------------------------------------
    # STAGE 2: TIME WINDOW SELECTION
    # -----------------------------------------------------

    print("\nSTAGE 2: TIME WINDOW SELECTION")

    selection_report = select_segments(
        start_time=args.start_time,
        end_time=args.end_time
    )

    print(
        json.dumps(
            selection_report,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nSTAGE 2: COMPLETED SUCCESSFULLY")

    # -----------------------------------------------------
    # STAGE 3: FACE DETECTION
    # -----------------------------------------------------

    detection_report = run_face_detection(
        selection_report
    )

    if detection_report["status"] != "PASSED":

        raise SystemExit("Stage 3 failed.")

    print("\nSTAGE 3: PASSED")

    print("\nALL CURRENT STAGES COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()