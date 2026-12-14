
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Meeting 2 test video
VIDEO_PATH = Path(
    r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test\TalkNetUse\input\meeting2.mp4"
)

# Matching WhisperX transcript for the meeting 2 test video
WHISPERX_JSON_PATH = Path(
    r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test\TalkNetUse\output\meeting2_whisperx\segments.json"
)

# Output directories
OUTPUT_ROOT_DIR = PROJECT_DIR / "output"


def output_dir_for_video(video_path: Path) -> Path:
    return OUTPUT_ROOT_DIR / Path(video_path).stem


OUTPUT_DIR = output_dir_for_video(VIDEO_PATH)
REPORT_DIR = OUTPUT_DIR / "reports"
MODEL_CACHE_DIR = OUTPUT_ROOT_DIR / "models"

# GPU configuration
REQUIRE_CUDA = True

# Stage 1 configuration
STAGE_NAME = "input_validation"
