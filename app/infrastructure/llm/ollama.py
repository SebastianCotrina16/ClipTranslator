from __future__ import annotations

import contextlib
import json
import logging
import re
import shutil
import struct
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from app.application.ports import LanguageModelError, TextCallback
from app.application.setup_advisor import translation_model_size
from app.infrastructure.gpu import free_vram_mb
from app.infrastructure.llm.gpu_layers import MB, ModelShape, layers_that_fit
from app.infrastructure.llm.http import (
    ERROR_BODY_PREVIEW,
    parse_json_object,
    validated_base_url,
)
from app.infrastructure.llm.text_model import SPLIT_VERSIONS, text_only_pieces
from app.infrastructure.process import start_in_background, stop_process_tree
from app.infrastructure.system_probe import ollama_executable

log = logging.getLogger(__name__)

OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
STARTUP_SECONDS = 30.0
STARTUP_POLL_SECONDS = 0.5
UNLOAD_SECONDS = 15.0
TEXT_ONLY_NAMESPACE = "cliptranslator"
MODEL_BLOB = re.compile(r"^FROM .*sha256-([0-9a-f]{64})", re.MULTILINE)
MODEL_PATH = re.compile(r"^FROM (.*sha256-[0-9a-f]{64})", re.MULTILINE)
SPARE_DISK_MB = 2048
RESERVED_VRAM_MB = 700
SMALL_RESERVE_MB = 350
DRAFT_TOKENS = 3
VRAM_HEADROOM = 1.1
MIN_CONTEXT = 4096
MAX_CONTEXT = 65536


NANOSECONDS = 1e9
RELOAD_SECONDS = 1.0
TIMING_FIELDS = {
    "load_seconds": "load_duration",
    "read_seconds": "prompt_eval_duration",
    "write_seconds": "eval_duration",
}


def empty_timings() -> dict[str, float]:
    return {"requests": 0, "loads": 0, **{name: 0.0 for name in TIMING_FIELDS}}


def context_size_for(system: str, user: str) -> int:
    estimated_tokens = (len(system) + len(user)) // 3
    needed = estimated_tokens * 3 + 512
    size = MIN_CONTEXT
    while size < needed and size < MAX_CONTEXT:
        size *= 2
    return size


_launched: list[subprocess.Popen] = []


def launch_server(executable: str) -> None:
    _launched.append(start_in_background([executable, "serve"]))


def stop_launched_servers() -> int:
    stopped = 0
    while _launched:
        process = _launched.pop()
        if process.poll() is None:
            stop_process_tree(process)
            stopped += 1
    return stopped


def _event_from(line: str) -> dict[str, Any]:
    try:
        event = json.loads(line)
    except ValueError as error:
        raise LanguageModelError("Ollama: unreadable response") from error
    if not isinstance(event, dict):
        raise LanguageModelError("Ollama: unreadable response")
    if "error" in event:
        raise LanguageModelError(f"Ollama: {event['error']}")
    return event


class OllamaModel:
    def __init__(
        self,
        model: str,
        url: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        cpu_threads: int | None = None,
        reserved_vram_mb: int = RESERVED_VRAM_MB,
    ) -> None:
        self.model = model
        self.url = validated_base_url(url, require_tls_for_remote=False)
        self.temperature = temperature
        self.cpu_threads = cpu_threads
        self._client = httpx.Client(timeout=httpx.Timeout(1800.0, connect=10.0))
        self._context = 0
        self._timings = empty_timings()
        self._reserved_vram_mb = reserved_vram_mb
        self._runs_as = model
        self._shape: ModelShape | None = None
        self._free_mb: float | None = None
        self._draft_tokens = DRAFT_TOKENS

    @property
    def description(self) -> str:
        return f"Ollama {self.model}"

    def is_running(self) -> bool:
        try:
            self._client.get(f"{self.url}/api/version", timeout=5).raise_for_status()
        except httpx.HTTPError:
            return False
        return True

    def installed_models(self) -> list[str]:
        try:
            response = self._client.get(f"{self.url}/api/tags", timeout=10)
            response.raise_for_status()
        except httpx.HTTPError:
            return []
        return [entry["name"] for entry in response.json().get("models", [])]

    def is_loaded(self) -> bool:
        try:
            response = self._client.get(f"{self.url}/api/ps", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError:
            return False
        names = {entry.get("name") for entry in response.json().get("models", [])}
        return self._runs_as in names or f"{self._runs_as}:latest" in names

    def is_local(self) -> bool:
        return urlparse(self.url).hostname in LOCAL_HOSTS

    def start_if_needed(self) -> bool:
        if self.is_running():
            return True
        executable = ollama_executable() if self.is_local() else None
        if executable is None:
            return False
        log.info("Ollama is not running; starting it in the background.")
        try:
            launch_server(executable)
        except OSError as error:
            log.warning("Could not start Ollama: %s", error)
            return False
        deadline = time.monotonic() + STARTUP_SECONDS
        while time.monotonic() < deadline:
            if self.is_running():
                return True
            time.sleep(STARTUP_POLL_SECONDS)
        return False

    def prepare(self, progress: Callable[[float, str], None] | None = None) -> list[str]:
        if not self.start_if_needed():
            raise LanguageModelError(
                f"Ollama is not responding. Open it (or install it from {OLLAMA_DOWNLOAD_URL}) "
                "or choose API translation in Settings."
            )
        self.pull(progress)
        self._use_text_only_version(progress)
        if self.is_loaded():
            if self._free_mb is not None:
                return []
            self.unload()
            self._wait_until_unloaded()
        self._free_mb = free_vram_mb()
        return self._vram_warnings()

    def _wait_until_unloaded(self) -> None:
        deadline = time.monotonic() + UNLOAD_SECONDS
        while self.is_loaded() and time.monotonic() < deadline:
            time.sleep(STARTUP_POLL_SECONDS)

    def _use_text_only_version(self, progress: Callable[[float, str], None] | None = None) -> None:
        try:
            self._runs_as, self._shape = self._text_only_version(progress)
        except (httpx.HTTPError, OSError, KeyError, TypeError, ValueError, struct.error) as error:
            log.info("Using %s as it is: %s", self.model, error)
            self._runs_as, self._shape = self.model, None

    def _text_only_version(
        self, progress: Callable[[float, str], None] | None = None
    ) -> tuple[str, ModelShape | None]:
        details = self._show(self.model)
        blobs = MODEL_BLOB.findall(details.get("modelfile", ""))
        text_blob = blobs[0] if len(blobs) == 2 and "projector_info" in details else None
        old_format = len(blobs) == 1 and blobs[0] in SPLIT_VERSIONS
        if old_format:
            text_blob = SPLIT_VERSIONS[blobs[0]]
        if text_blob is None or not details.get("renderer"):
            log.info("Using %s as it is: it has no separate text part.", self.model)
            return self.model, None
        name = f"{TEXT_ONLY_NAMESPACE}/{self.model.rsplit('/', 1)[-1]}"
        sizes = self._sizes()
        if name not in sizes or MODEL_BLOB.findall(self._show(name)["modelfile"]) != [text_blob]:
            if old_format:
                self._add_text_part(details["modelfile"], text_blob, progress)
            request = {"model": name, "files": {"model.gguf": f"sha256:{text_blob}"}}
            request |= {key: details[key] for key in ("template", "renderer", "parser")}
            self._client.post(
                f"{self.url}/api/create", json=request | {"stream": False}
            ).raise_for_status()
            sizes = self._sizes()
        info = self._show(name)["model_info"]
        blocks = int(info[f"{info['general.architecture']}.block_count"])
        return name, ModelShape(sizes[name] / MB, blocks)

    def _add_text_part(
        self,
        modelfile: str,
        text_blob: str,
        progress: Callable[[float, str], None] | None,
    ) -> None:
        address = f"{self.url}/api/blobs/sha256:{text_blob}"
        if self._client.head(address).status_code == httpx.codes.OK:
            return
        source = Path(MODEL_PATH.findall(modelfile)[0])
        needed = source.stat().st_size + SPARE_DISK_MB * MB
        if shutil.disk_usage(source.parent).free < needed:
            raise OSError(f"{needed / 1024 / MB:.0f} GB of free disk space are needed")
        log.info("Preparing the text part of %s. This happens only once.", self.model)
        report = None if progress is None else lambda fraction: progress(fraction, "preparing")
        self._client.post(address, content=text_only_pieces(source, report)).raise_for_status()

    def _show(self, name: str) -> dict[str, Any]:
        response = self._client.post(f"{self.url}/api/show", json={"model": name})
        response.raise_for_status()
        return response.json()

    def _sizes(self) -> dict[str, int]:
        response = self._client.get(f"{self.url}/api/tags", timeout=10)
        response.raise_for_status()
        return {entry["name"]: entry["size"] for entry in response.json().get("models", [])}

    def _gpu_layers(self) -> int | None:
        if self._shape is None or self._free_mb is None:
            return None
        if self._shape.needed_mb(self._context) + self._reserved_vram_mb <= self._free_mb:
            return None
        return layers_that_fit(self._shape, self._free_mb, self._reserved_vram_mb, self._context)

    def pull(self, progress: Callable[[float, str], None] | None = None) -> None:
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted in self.installed_models():
            return
        try:
            with self._client.stream(
                "POST", f"{self.url}/api/pull", json={"model": self.model, "stream": True}
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    self._handle_pull_event(line, progress)
        except httpx.HTTPError as error:
            raise LanguageModelError(f"Could not download {self.model}: {error}") from error

    @staticmethod
    def _handle_pull_event(line: str, progress: Callable[[float, str], None] | None) -> None:
        if not line:
            return
        event = json.loads(line)
        if "error" in event:
            raise LanguageModelError(f"Ollama: {event['error']}")
        if progress and event.get("total"):
            progress(event.get("completed", 0) / event["total"], event.get("status", ""))

    def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        on_text: TextCallback | None = None,
    ) -> dict[str, Any]:
        self._context = max(self._context, context_size_for(system, user))
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "num_ctx": self._context,
        }
        if self.cpu_threads:
            options["num_thread"] = self.cpu_threads
        layers = self._gpu_layers()
        if layers is not None:
            options["num_gpu"] = layers
        if self._shape is not None and self._draft_tokens:
            options["draft_num_predict"] = self._draft_tokens
        payload: dict[str, Any] = {
            "model": self._runs_as,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema,
            "stream": True,
            "think": False,
            "options": options,
        }
        try:
            data = self._stream_chat(payload, on_text)
        except LanguageModelError as error:
            if "think" in str(error):
                payload.pop("think")
            elif options.pop("draft_num_predict", None):
                log.warning("Retrying without speculative decoding: %s", error)
                self._draft_tokens = 0
            else:
                raise
            data = self._stream_chat(payload, on_text)
        self._record(data)
        return parse_json_object(data["message"]["content"])

    def _stream_chat(self, payload: dict[str, Any], on_text: TextCallback | None) -> dict[str, Any]:
        parts: list[str] = []
        final: dict[str, Any] = {}
        try:
            with self._client.stream("POST", f"{self.url}/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", "replace")
                    raise LanguageModelError(
                        f"Ollama {response.status_code}: {body[:ERROR_BODY_PREVIEW]}"
                    )
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = _event_from(line)
                    piece = event.get("message", {}).get("content", "")
                    if piece:
                        parts.append(piece)
                        if on_text is not None:
                            on_text(piece)
                    if event.get("done"):
                        final = event
        except httpx.HTTPError as error:
            raise LanguageModelError(f"Ollama: {error}") from error
        final["message"] = {"content": "".join(parts)}
        return final

    def take_timings(self) -> dict[str, float]:
        taken, self._timings = self._timings, empty_timings()
        layers = self._gpu_layers()
        placed = {} if layers is None else {"gpu_layers": layers}
        return {name: round(value, 2) for name, value in taken.items()} | placed

    def _record(self, data: dict[str, Any]) -> None:
        self._timings["requests"] += 1
        for name, field in TIMING_FIELDS.items():
            self._timings[name] += data.get(field, 0) / NANOSECONDS
        self._timings["loads"] += data.get("load_duration", 0) / NANOSECONDS > RELOAD_SECONDS

    def unload(self) -> None:
        self._context = 0
        with contextlib.suppress(httpx.HTTPError):
            self._client.post(
                f"{self.url}/api/generate", json={"model": self._runs_as, "keep_alive": 0}
            )

    def _vram_warnings(self) -> list[str]:
        size = translation_model_size(self.model)
        free = self._free_mb
        needed = size * VRAM_HEADROOM if size else None
        if self._shape is not None:
            needed = (self._shape.needed_mb(MIN_CONTEXT) + self._reserved_vram_mb) / 1024
        if needed is None or free is None or free / 1024 >= needed:
            return []
        return [
            f"Only {free / 1024:.1f} GB free on the GPU and {self.model} needs about "
            f"{needed:.1f} GB: part of it will run on the CPU and translation "
            "will be much slower. Close programs using the GPU (games, OBS, "
            "hardware-accelerated browsers) or choose a smaller model."
        ]
