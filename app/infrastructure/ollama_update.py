from __future__ import annotations

import logging
import os
import re
import subprocess

from app.application.updates import version_key
from app.config.settings import TranslationSettings
from app.infrastructure.llm.ollama import OllamaModel, stop_launched_servers
from app.infrastructure.process import run_hidden
from app.infrastructure.system_probe import ollama_executable

log = logging.getLogger(__name__)

RECOMMENDED_OLLAMA = "0.40.26"
NO_SERVER = "127.0.0.1:9"
VERSION = re.compile(r"version is v?(\d+\.\d+\.\d+)")
VERSION_SECONDS = 20
UPDATE_SECONDS = 3600
WINGET_UPGRADE = [
    "winget",
    "upgrade",
    "--id",
    "Ollama.Ollama",
    "-e",
    "--silent",
    "--accept-source-agreements",
    "--accept-package-agreements",
]


class OllamaUpdateError(RuntimeError):
    pass


def installed_ollama_version() -> str | None:
    executable = ollama_executable()
    if executable is None:
        return None
    try:
        result = run_hidden(
            [executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=VERSION_SECONDS,
            env=os.environ | {"OLLAMA_HOST": NO_SERVER},
        )
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("Could not read the Ollama version: %s", error)
        return None
    found = VERSION.findall(f"{result.stdout}\n{result.stderr}")
    return found[-1] if found else None


def outdated_ollama(settings: TranslationSettings) -> str | None:
    if settings.backend != "ollama" or not OllamaModel("", settings.ollama_url).is_local():
        return None
    installed = installed_ollama_version()
    current, wanted = version_key(installed or ""), version_key(RECOMMENDED_OLLAMA)
    if current is None or wanted is None or current >= wanted:
        return None
    return installed


def update_ollama() -> str:
    before = installed_ollama_version()
    stop_launched_servers()
    try:
        result = run_hidden(
            WINGET_UPGRADE,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=UPDATE_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise OllamaUpdateError("Windows could not run the Ollama update.") from error
    after = installed_ollama_version()
    old, new = version_key(before or ""), version_key(after or "")
    if new is None or (old is not None and new <= old):
        log.warning("winget ended with %s: %s", result.returncode, (result.stdout or "")[-500:])
        raise OllamaUpdateError("Windows could not update Ollama on its own.")
    log.info("Ollama was updated from %s to %s.", before, after)
    return after or ""
