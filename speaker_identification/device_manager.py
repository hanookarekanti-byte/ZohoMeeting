from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Callable, TypeVar

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class DeviceReport:
    torch_available: bool
    torch_version: str | None
    cuda_build: str | None
    cuda_available: bool
    cuda_test_passed: bool
    selected_torch_device: str
    gpu_name: str | None
    total_vram_bytes: int | None
    free_vram_bytes: int | None
    fallback_reason: str | None
    probe_peak_allocated_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_torch_device(torch_module: Any | None = None) -> DeviceReport:
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            LOGGER.warning("PyTorch is unavailable; identity Torch device is CPU: %s", exc)
            return DeviceReport(
                False, None, None, False, False, "cpu", None, None, None,
                "PyTorch is not installed.",
            )

    torch_version = str(getattr(torch_module, "__version__", "unknown"))
    cuda_build = getattr(getattr(torch_module, "version", None), "cuda", None)
    try:
        if not torch_module.cuda.is_available():
            return DeviceReport(
                True, torch_version, cuda_build, False, False, "cpu", None,
                None, None, "torch.cuda.is_available() returned false.",
            )

        properties = torch_module.cuda.get_device_properties(0)
        total_vram = int(getattr(properties, "total_memory", 0)) or None
        try:
            free_vram, _ = torch_module.cuda.mem_get_info(0)
            free_vram = int(free_vram)
        except (AttributeError, RuntimeError):
            free_vram = None

        try:
            torch_module.cuda.reset_peak_memory_stats(0)
        except (AttributeError, RuntimeError):
            LOGGER.debug("CUDA peak-memory reset is unavailable.", exc_info=True)
        probe = torch_module.randn((128, 128), device="cuda:0")
        result = probe @ probe
        torch_module.cuda.synchronize(0)
        if not bool(torch_module.isfinite(result).all().item()):
            raise RuntimeError("CUDA smoke inference returned non-finite values.")

        try:
            peak_allocated = int(torch_module.cuda.max_memory_allocated(0))
        except (AttributeError, RuntimeError):
            peak_allocated = None
        del result, probe
        torch_module.cuda.empty_cache()
        return DeviceReport(
            True,
            torch_version,
            cuda_build,
            True,
            True,
            "cuda:0",
            str(properties.name),
            total_vram,
            free_vram,
            None,
            peak_allocated,
        )
    except Exception as exc:
        try:
            torch_module.cuda.empty_cache()
        except Exception:
            LOGGER.debug("Could not clear CUDA cache after failed device probe.", exc_info=True)
        LOGGER.warning("CUDA inference probe failed; selecting CPU: %s", exc)
        return DeviceReport(
            True,
            torch_version,
            cuda_build,
            True,
            False,
            "cpu",
            None,
            None,
            None,
            f"CUDA smoke inference failed: {type(exc).__name__}: {exc}",
        )


def run_with_torch_fallback(
    operation: Callable[[str], T],
    report: DeviceReport | None = None,
) -> tuple[T, str]:
    selection = report or inspect_torch_device()
    if selection.selected_torch_device != "cuda:0":
        LOGGER.info("Running optional PyTorch component on CPU.")
        return operation("cpu"), "cpu"

    try:
        result = operation("cuda:0")
        import torch

        torch.cuda.synchronize(0)
        return result, "cuda:0"
    except Exception as cuda_error:
        LOGGER.warning(
            "CUDA inference failed; retrying the component on CPU: %s",
            cuda_error,
            exc_info=True,
        )
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            LOGGER.debug("Could not clear CUDA cache before CPU retry.", exc_info=True)
        try:
            return operation("cpu"), "cpu"
        except Exception as cpu_error:
            raise RuntimeError(
                "Optional component failed on CUDA and CPU. "
                f"CUDA error: {cuda_error}; CPU error: {cpu_error}"
            ) from cpu_error


def component_device_report(torch_device: str) -> dict[str, str]:
    return {
        "optional_pytorch_models": torch_device,
        "pyav_decode": "cpu",
        "opencv_face_detection": "cpu",
        "opencv_optical_flow": "cpu",
        "tesseract_ocr": "cpu",
        "audio_video_matching": "cpu",
        "faiss": "existing application configuration",
        "sentence_transformers": "existing ingestion configuration",
        "ollama": "independent local service configuration",
    }
