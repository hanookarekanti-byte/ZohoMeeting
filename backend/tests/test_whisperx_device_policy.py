import pytest

from whisperx_full_diarization.device_policy import (
    MIN_FREE_CUDA_BYTES_FOR_DIARIZATION,
    MIN_TOTAL_CUDA_BYTES_FOR_DIARIZATION,
    select_diarization_device,
)


def test_auto_uses_cpu_when_free_cuda_memory_is_below_threshold():
    assert select_diarization_device(
        "auto",
        "cuda",
        MIN_FREE_CUDA_BYTES_FOR_DIARIZATION - 1,
        MIN_TOTAL_CUDA_BYTES_FOR_DIARIZATION,
    ) == "cpu"


def test_auto_uses_cpu_when_cuda_memory_cannot_be_checked():
    assert select_diarization_device("auto", "cuda", None, None) == "cpu"


def test_auto_uses_cpu_when_gpu_is_below_total_memory_threshold():
    assert select_diarization_device(
        "auto",
        "cuda",
        MIN_FREE_CUDA_BYTES_FOR_DIARIZATION,
        MIN_TOTAL_CUDA_BYTES_FOR_DIARIZATION - 1,
    ) == "cpu"


def test_auto_keeps_cuda_when_free_memory_is_sufficient():
    assert select_diarization_device(
        "auto",
        "cuda",
        MIN_FREE_CUDA_BYTES_FOR_DIARIZATION,
        MIN_TOTAL_CUDA_BYTES_FOR_DIARIZATION,
    ) == "cuda"


def test_explicit_cpu_and_cuda_modes_are_respected():
    assert select_diarization_device("cpu", "cpu", None, None) == "cpu"
    assert select_diarization_device("cuda", "cuda", 0, 0) == "cuda"


def test_invalid_device_mode_is_rejected():
    with pytest.raises(ValueError, match="device_mode"):
        select_diarization_device("mps", "cpu", None, None)
