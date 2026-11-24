from pathlib import Path
from datetime import datetime

path = Path("whisperx_full_diarization/run_pipeline.py")
source = path.read_text(encoding="utf-8")

old = """from omegaconf import ListConfig
from omegaconf.base import ContainerMetadata
"""

new = """import typing
from omegaconf import ListConfig
from omegaconf.base import ContainerMetadata
"""

if source.count(old) != 1:
    raise RuntimeError("Expected imports not found exactly once. No changes made.")

source = source.replace(old, new, 1)

old_safe = "torch.serialization.add_safe_globals([ListConfig, ContainerMetadata])"
new_safe = "torch.serialization.add_safe_globals([ListConfig, ContainerMetadata, typing.Any])"

if source.count(old_safe) != 1:
    raise RuntimeError("Expected safe-loading line not found exactly once. No changes made.")

source = source.replace(old_safe, new_safe, 1)

backup = path.with_name(
    path.name + ".backup_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
path.write_text(source, encoding="utf-8")

print("[SUCCESS] Added typing.Any to the safe allowlist.")
print("[BACKUP]", backup)
