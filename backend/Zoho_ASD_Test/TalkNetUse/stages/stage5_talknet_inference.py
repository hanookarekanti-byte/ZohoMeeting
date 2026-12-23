import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import config


def run_talknet(
    video_path,
    start_seconds,
    end_seconds,
    run_id,
    in_memory_threshold=2000,
):
    import cv2
    import torch

    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("TalkNet start time must be before its end time.")

    project_dir = Path(__file__).resolve().parent.parent
    talknet_repo = (
        project_dir.parent / "model" / "fast-asd" / "talknet"
    )
    run_dir = config.OUTPUT_DIR / "talknet_runs" / run_id
    report_path = (
        config.REPORT_DIR / f"talknet_{run_id}.json"
    )
    video_path = Path(video_path)

    device_mode = os.environ.get("ZOHOMEETINGIQ_DEVICE", "auto").strip().lower()
    if device_mode not in {"auto", "cpu", "cuda"}:
        raise ValueError("ZOHOMEETINGIQ_DEVICE must be auto, cpu, or cuda.")
    if device_mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "ZOHOMEETINGIQ_DEVICE=cuda was requested, but CUDA is unavailable."
        )
    device = torch.device(
        "cuda"
        if device_mode != "cpu" and torch.cuda.is_available()
        else "cpu"
    )
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if not (talknet_repo / "pretrain_TalkSet.model").is_file():
        raise FileNotFoundError(
            f"TalkNet pretrained model is missing: "
            f"{talknet_repo / 'pretrain_TalkSet.model'}"
        )
    if run_dir.exists():
        raise FileExistsError(
            f"TalkNet run directory already exists: {run_dir}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if video_fps <= 0:
        raise RuntimeError("Invalid video FPS.")

    run_dir.mkdir(parents=True)
    talknet_repo_string = str(talknet_repo)
    if talknet_repo_string not in sys.path:
        sys.path.insert(0, talknet_repo_string)

    original_cwd = Path.cwd()
    try:
        os.chdir(talknet_repo)
        import demoTalkNet

        demoTalkNet.save_path = str(run_dir) + os.sep
        demoTalkNet.pyaviPath = str(run_dir / "pyavi")
        demoTalkNet.pyframesPath = str(run_dir / "pyframes")
        demoTalkNet.pyworkPath = str(run_dir / "pywork")
        demoTalkNet.pycropPath = str(run_dir / "pycrop")
        demoTalkNet.videoFilePath = str(run_dir / "pyavi" / "video.avi")
        demoTalkNet.audioFilePath = str(run_dir / "pyavi" / "audio.wav")

        print("GPU:", torch.cuda.get_device_name(0))
        print("Loading TalkNet and S3FD...")
        def run_inference(selected_device):
            model, detector = demoTalkNet.setup(device=selected_device)
            print("TalkNet device:", selected_device)
            print(
                f"Running TalkNet from {start_seconds:.3f}s "
                f"to {end_seconds:.3f}s..."
            )
            return demoTalkNet.main(
                model,
                detector,
                str(video_path),
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                return_visualization=False,
                face_detection_stride=5,
                in_memory_threshold=in_memory_threshold,
            )

        try:
            results = run_inference(device)
        except Exception as error:
            message = str(error).casefold()
            cuda_failure = isinstance(error, torch.cuda.OutOfMemoryError) or any(
                marker in message
                for marker in (
                    "cuda",
                    "cudnn",
                    "cublas",
                    "out of memory",
                    "device-side assert",
                    "no kernel image",
                    "insufficient driver",
                )
            )
            if (
                device.type != "cuda"
                or device_mode != "auto"
                or not cuda_failure
            ):
                raise
            print(
                "[GPU FALLBACK] TalkNet failed on CUDA; retrying on CPU: "
                f"{error}"
            )
            torch.cuda.empty_cache()
            shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True)
            device = torch.device("cpu")
            results = run_inference(device)
    finally:
        os.chdir(original_cwd)

    track_ids = set()
    score_counts = Counter()
    frames_with_faces = 0
    frames_with_active_faces = 0
    output_frames = []

    for frame in results:
        faces = frame.get("faces", [])
        if faces:
            frames_with_faces += 1
        if any(face["raw_score"] >= 0 for face in faces):
            frames_with_active_faces += 1
        for face in faces:
            track_ids.add(face["track_id"])
            score_counts[
                "active" if face["raw_score"] >= 0 else "inactive"
            ] += 1

        frame_number = frame["frame_number"]
        output_frames.append({
            "frame_number": frame_number,
            # TalkNet returns source-video frame indices, not its feature FPS.
            "timestamp_seconds": frame_number / video_fps,
            "faces": faces,
        })

    report = {
        "status": "completed",
        "video_path": str(video_path),
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "detection_stride": 1,
        "talknet_fps": 25,
        "video_fps": video_fps,
        "total_output_frames": len(results),
        "frames_with_faces": frames_with_faces,
        "frames_with_active_faces": frames_with_active_faces,
        "unique_track_ids": sorted(track_ids),
        "track_count": len(track_ids),
        "face_score_counts": dict(score_counts),
        "frames": output_frames,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("TalkNet report:", report_path)
    print("TalkNet temporary files:", run_dir)
    return report_path
