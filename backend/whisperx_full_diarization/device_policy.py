MIN_TOTAL_CUDA_BYTES_FOR_DIARIZATION = 6 * 1024**3
MIN_FREE_CUDA_BYTES_FOR_DIARIZATION = 3 * 1024**3


def select_diarization_device(
    device_mode: str,
    asr_device: str,
    free_cuda_bytes: int | None,
    total_cuda_bytes: int | None,
) -> str:
    if device_mode not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_mode must be auto, cpu, or cuda.")
    if asr_device not in {"cpu", "cuda"}:
        raise ValueError("asr_device must be cpu or cuda.")
    if device_mode == "cpu" or asr_device == "cpu":
        return "cpu"
    if device_mode == "cuda":
        return "cuda"
    if (
        free_cuda_bytes is None
        or free_cuda_bytes < MIN_FREE_CUDA_BYTES_FOR_DIARIZATION
        or total_cuda_bytes is None
        or total_cuda_bytes < MIN_TOTAL_CUDA_BYTES_FOR_DIARIZATION
    ):
        return "cpu"
    return "cuda"
