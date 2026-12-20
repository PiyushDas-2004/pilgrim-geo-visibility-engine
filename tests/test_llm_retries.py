"""Free-tier realities: rate limits, overloaded and retired models. No network: httpx.post is scripted."""
import httpx
import pytest

from app import config, llm

REAL_EMBED = llm.embed   # captured at import, before conftest swaps in the fake


@pytest.fixture
def scripted(monkeypatch):
    calls = []
    script = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(url.split("/models/")[1].split("?")[0] if "/models/" in url else url)
        step = script.pop(0)
        return step if isinstance(step, httpx.Response) else step()
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(config.settings, "gemini_api_key", "k")
    monkeypatch.setattr(config.settings, "llm_provider", "gemini")
    return script, calls


def ok_text(t):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": t}]}}]})


def test_retries_a_503_then_succeeds_and_drops_thought_parts(scripted):
    script, calls = scripted
    script += [httpx.Response(503, json={"error": {"message": "high demand"}}), ok_text("Pilgrim serum")]
    assert llm.gemini_text("q", model="gemini-3.5-flash-lite") == "Pilgrim serum"
    assert len(calls) == 2


def test_falls_back_to_the_next_model_when_one_is_retired(scripted, monkeypatch):
    script, calls = scripted
    monkeypatch.setattr(config.settings, "gemini_model", "retired-model")
    monkeypatch.setattr(config.settings, "gemini_fallback_models", "backup-model")
    script += [httpx.Response(404, json={"error": {"message": "no longer available to new users"}}), ok_text("ok")]
    assert llm.gemini_text("q") == "ok"
    assert calls == ["retired-model:generateContent", "backup-model:generateContent"]


def test_bad_key_stops_without_trying_other_models(scripted, monkeypatch):
    script, calls = scripted
    monkeypatch.setattr(config.settings, "gemini_fallback_models", "backup-model")
    script += [httpx.Response(400, json={"error": {"message": "API key not valid"}})]
    with pytest.raises(llm.LLMError, match="HTTP 400"):
        llm.gemini_text("q")
    assert len(calls) == 1


def test_everything_down_is_a_clear_error_not_a_hang(scripted, monkeypatch):
    script, calls = scripted
    monkeypatch.setattr(config.settings, "gemini_fallback_models", "")
    script += [httpx.Response(503, json={"error": {"message": "x"}})] * 3
    with pytest.raises(llm.LLMError):
        llm.gemini_text("q", model="m", tries=3)
    assert len(calls) == 3


def test_embeddings_wait_out_a_rate_limit(scripted):
    script, calls = scripted
    vec = {"embeddings": [{"values": [0.1, 0.2]}] * 2}
    script += [httpx.Response(429, json={}), httpx.Response(200, json=vec)]
    assert REAL_EMBED(["a", "b"], batch=25, pause=0) == [[0.1, 0.2], [0.1, 0.2]]
    assert len(calls) == 2


def test_embeddings_give_up_with_a_clear_error_after_repeated_limits(scripted):
    script, calls = scripted
    script += [httpx.Response(429, json={})] * 5
    with pytest.raises(llm.LLMError, match="429"):
        REAL_EMBED(["a"], batch=25, pause=0)
