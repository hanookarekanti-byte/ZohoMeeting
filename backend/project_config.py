import hashlib
import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parent

load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(PROJECT_ROOT / "env", override=False)

raw_data_dir = os.getenv("BRAIN_LOCAL_DATA_DIR", "").strip()

if raw_data_dir:
    configured_path = Path(raw_data_dir).expanduser()
    DATA_DIR = (
        configured_path
        if configured_path.is_absolute()
        else REPO_ROOT / configured_path
    ).resolve()
else:
    DATA_DIR = REPO_ROOT / "data"

raw_model_cache_dir = os.getenv("ZOHOMEETINGIQ_MODEL_CACHE_DIR", "").strip()
if raw_model_cache_dir:
    configured_model_cache = Path(raw_model_cache_dir).expanduser()
    MODEL_CACHE_DIR = (
        configured_model_cache
        if configured_model_cache.is_absolute()
        else REPO_ROOT / configured_model_cache
    ).resolve()
elif raw_data_dir:
    if DATA_DIR == (REPO_ROOT / "data").resolve():
        MODEL_CACHE_DIR = DATA_DIR / "_model_cache"
    else:
        MODEL_CACHE_DIR = (
            Path.home() / ".cache" / "meetingiq" / "models"
        ).resolve()
else:
    MODEL_CACHE_DIR = DATA_DIR / "_model_cache"

ZOHO_VIDEO_DIR = DATA_DIR / "zoho_hybrid_pipeline" / "videos"


def zoho_video_path(recording_id: str) -> Path:
    recording_key = hashlib.sha256(recording_id.encode("utf-8")).hexdigest()
    return ZOHO_VIDEO_DIR / "{}.mp4".format(recording_key)


RECORDING_DIR = DATA_DIR / "recording_001"
RUNTIME_DIR = DATA_DIR / "_runtime"


def configure_runtime():
    temp_dir = RUNTIME_DIR / "temp"
    hf_cache = MODEL_CACHE_DIR / "huggingface"
    torch_cache = MODEL_CACHE_DIR / "torch"

    for directory in (
        temp_dir,
        hf_cache,
        hf_cache / "hub",
        hf_cache / "xet",
        torch_cache,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    os.environ.update({
        "TEMP": str(temp_dir),
        "TMP": str(temp_dir),
        "HF_HOME": str(hf_cache),
        "HF_HUB_CACHE": str(hf_cache / "hub"),
        "HF_XET_CACHE": str(hf_cache / "xet"),
        "TORCH_HOME": str(torch_cache),
        "XDG_CACHE_HOME": str(hf_cache),
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })


def get_ffmpeg_bin():
    ffmpeg_executable = shutil.which("ffmpeg")
    if ffmpeg_executable:
        return Path(ffmpeg_executable).resolve().parent

    if os.name == "nt":
        search_roots = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages",
        )
        for root in search_roots:
            if not root.exists():
                continue
            for candidate in root.rglob("ffmpeg.exe"):
                if candidate.is_file():
                    bin_dir = candidate.resolve().parent
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                    return bin_dir

    return None


def configure_ffmpeg_dll():
    ffmpeg_bin = get_ffmpeg_bin()

    if ffmpeg_bin and os.name == "nt" and hasattr(os, "add_dll_directory"):
        return os.add_dll_directory(str(ffmpeg_bin))

    return None
