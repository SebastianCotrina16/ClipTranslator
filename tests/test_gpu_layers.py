from __future__ import annotations

import json

import httpx
import pytest

from app.application.ports import LanguageModelError
from app.infrastructure.llm import ollama
from app.infrastructure.llm.gpu_layers import ModelShape, layers_that_fit
from app.infrastructure.llm.ollama import OllamaModel

QWEN_9B = ModelShape(5418, 33)
TEXT, VISION = "a" * 64, "b" * 64


@pytest.mark.parametrize(("layers", "used"), [(19, 3490), (22, 3862), (24, 4110), (27, 4501)])
def test_the_estimate_covers_what_the_engine_really_used(layers: int, used: int) -> None:
    estimated = QWEN_9B.fixed_mb(4096) + QWEN_9B.layer_mb * layers
    assert used - 60 <= estimated <= used + 400


def test_the_reserve_is_left_free_for_other_programs() -> None:
    layers = layers_that_fit(QWEN_9B, 4400, 700, 4096)
    assert 17 <= layers <= 22
    assert layers < layers_that_fit(QWEN_9B, 4400, 350, 4096)
    assert layers > layers_that_fit(QWEN_9B, 4400, 700, 16384)
    assert layers_that_fit(QWEN_9B, 500, 700, 4096) == 0
    assert layers_that_fit(QWEN_9B, 24000, 700, 4096) == 34


class FakeOllama:
    def __init__(self, blobs: list[str]) -> None:
        self.blobs = blobs
        self.models = {"qwen3.5:9b": 6_600_000_000}
        self.created: list[dict] = []
        self.chats: list[dict] = []
        self.loaded: list[str] = []
        self.unloads = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        if path == "/api/version":
            return httpx.Response(200, json={"version": "1"})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": name} for name in self.loaded]})
        if path == "/api/generate":
            self.unloads += 1
            self.loaded.clear()
            return httpx.Response(200, json={})
        if path == "/api/tags":
            models = [{"name": name, "size": size} for name, size in self.models.items()]
            return httpx.Response(200, json={"models": models})
        if path == "/api/create":
            self.created.append(body)
            self.models[body["model"]] = 5_681_599_210
            return httpx.Response(200, json={"status": "success"})
        if path == "/api/show":
            blobs = self.blobs if body["model"] == "qwen3.5:9b" else self.blobs[:1]
            details = {
                "modelfile": "\n".join(f"FROM C:/blobs/sha256-{blob}" for blob in blobs),
                "template": "{{ .Prompt }}",
                "renderer": "qwen3.5",
                "parser": "qwen3.5",
                "model_info": {"general.architecture": "qwen35", "qwen35.block_count": 33},
            }
            return httpx.Response(
                200, json=details | ({"projector_info": {}} if len(blobs) > 1 else {})
            )
        self.chats.append(body)
        self.loaded = [body["model"]]
        return httpx.Response(200, json={"message": {"content": "{}"}, "done": True})


def prepared(server: FakeOllama, free_mb: int, monkeypatch: pytest.MonkeyPatch) -> OllamaModel:
    monkeypatch.setattr(ollama, "free_vram_mb", lambda: free_mb)
    model = OllamaModel("qwen3.5:9b")
    model._client = httpx.Client(transport=httpx.MockTransport(server))
    model.prepare()
    model.complete("system", "user", {})
    return model


def test_the_vision_part_is_left_out_and_created_once(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeOllama([TEXT, VISION])
    prepared(server, 4400, monkeypatch)
    model = prepared(server, 4400, monkeypatch)
    assert [entry["files"] for entry in server.created] == [{"model.gguf": f"sha256:{TEXT}"}]
    assert server.chats[-1]["model"] == "cliptranslator/qwen3.5:9b"
    assert 17 <= server.chats[-1]["options"]["num_gpu"] <= 22
    assert model.description == "Ollama qwen3.5:9b"


def test_a_big_gpu_is_left_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeOllama([TEXT, VISION])
    prepared(server, 20000, monkeypatch)
    assert "num_gpu" not in server.chats[-1]["options"]


def test_a_model_without_vision_runs_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeOllama([TEXT])
    prepared(server, 4400, monkeypatch)
    assert server.created == []
    assert server.chats[-1]["model"] == "qwen3.5:9b"
    assert "num_gpu" not in server.chats[-1]["options"]


def test_a_failure_while_drafting_is_retried_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeOllama([TEXT, VISION])
    model = prepared(server, 4400, monkeypatch)
    drafts: list[int | None] = []

    def stream(payload: dict, on_text: object) -> dict:
        drafts.append(payload["options"].get("draft_num_predict"))
        if drafts[-1]:
            raise LanguageModelError("runner crashed")
        return {"message": {"content": "{}"}}

    monkeypatch.setattr(model, "_stream_chat", stream)
    model.complete("system", "user", {})
    model.complete("system", "user", {})
    assert drafts == [3, None, None]


def test_a_model_left_loaded_does_not_skip_the_memory_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = FakeOllama([TEXT, VISION])
    first = prepared(server, 4400, monkeypatch)
    first.prepare()
    assert server.unloads == 0
    prepared(server, 4400, monkeypatch)
    assert server.unloads == 1
    layers = [chat["options"]["num_gpu"] for chat in server.chats]
    assert layers[0] == layers[1] < 34
