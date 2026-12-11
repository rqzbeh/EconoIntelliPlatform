"""Locate the explicitly configured or local reference R for test fixtures."""

import os
from pathlib import Path
import shutil


def find_rscript(workspace: Path) -> Path | None:
    configured = os.environ.get("ECONO_RSCRIPT")
    if configured:
        resolved = shutil.which(configured)
        return Path(resolved).resolve() if resolved else None
    if os.name == "nt":
        local = workspace / ".local" / "R-4.6.2" / "bin" / "Rscript.exe"
        if local.is_file():
            return local
    resolved = shutil.which("Rscript")
    return Path(resolved).resolve() if resolved else None


def reference_r_environment(workspace: Path) -> dict[str, str]:
    env = {**os.environ, "LC_ALL": "C", "TZ": "UTC"}
    local = workspace / ".local" / "econo-r-lib"
    if not env.get("R_LIBS_USER") and local.is_dir():
        env["R_LIBS_USER"] = str(local)
    return env
