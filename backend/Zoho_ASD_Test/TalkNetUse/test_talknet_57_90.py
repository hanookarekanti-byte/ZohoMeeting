import config
from stages.stage5_talknet_inference import run_talknet


def main():
    run_talknet(
        video_path=config.VIDEO_PATH,
        start_seconds=57,
        end_seconds=90,
        run_id="baseline_57_90",
    )


if __name__ == "__main__":
    main()
