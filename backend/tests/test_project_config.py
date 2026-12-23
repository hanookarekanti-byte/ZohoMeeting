import importlib
from pathlib import Path

import project_config


def test_model_cache_can_use_persistent_path_separate_from_scratch(
    monkeypatch,
    tmp_path,
):
    scratch = tmp_path / "worker-scratch" / "data"
    model_cache = tmp_path / "model-cache" / "hf-torch"
    with monkeypatch.context() as environment:
        environment.setenv("BRAIN_LOCAL_DATA_DIR", str(scratch))
        environment.setenv(
            "ZOHOMEETINGIQ_MODEL_CACHE_DIR",
            str(model_cache),
        )
        configured = importlib.reload(project_config)

        assert configured.DATA_DIR == scratch.resolve()
        assert configured.MODEL_CACHE_DIR == model_cache.resolve()

    importlib.reload(project_config)
