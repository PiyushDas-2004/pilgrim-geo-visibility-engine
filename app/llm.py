"""Thin clients for Gemini (text, JSON, embeddings, and Gemma through the same API) and local Ollama.

Every call has a timeout, a short retry on 429/5xx, and falls through to the
next Gemini model if one is retired (404) or overloaded. Errors raise LLMError
with a message safe to show on the dashboard (never the API key)."""
from __future__ import annotations

import json
import time

import httpx

from app import config

GEMINI = "https://generativelanguage.googleapis.com/v1beta/models/{model}:{method}"



class LLMError(Exception):
    pass


def _post(url: str, *, json_body: dict, headers: dict | None = None, timeout: float = 60, tries: int = 3) -> httpx.Response:
    last = None
    for i in range(tries):
        try:
            r = httpx.post(url, json=json_body, headers=headers or {}, timeout=timeout)
        except httpx.HTTPError as e:
            last = f"network error: {type(e).__name__}"
            time.sleep(2 * (i + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504) and i < tries - 1:
            last = f"HTTP {r.status_code}"
            time.sleep(min(20, 4 * (i + 1)))
            continue
        return r
    raise LLMError(f"Request failed after {tries} tries ({last})")


def _gemini_models() -> list[str]:
    s = config.settings
    return [s.gemini_model] + [m.strip() for m in s.gemini_fallback_models.split(",") if m.strip()]


def ollama_text(prompt: str, *, system: str = "", temperature: float = 0.7, json_schema: dict | None = None) -> str:
    s = config.settings
    # Ollama defaults to a 4,096-token window, which silently cuts long batches: ask for 16k.
    body = {"model": s.ollama_model, "stream": False, "options": {"temperature": temperature, "num_ctx": 16384},
            "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]}
    if json_schema:
        body["format"] = json_schema
    try:
        r = httpx.post(s.ollama_url.rstrip("/") + "/api/chat", json=body, timeout=600)
    except httpx.HTTPError as e:
        raise LLMError(f"Local model unreachable: {type(e).__name__}") from e
    if r.status_code != 200:
        raise LLMError(f"Local model failed: HTTP {r.status_code}")
    return r.json()["message"]["content"].strip()


def gemini_text(prompt: str, *, system: str = "", temperature: float = 1.0, json_schema: dict | None = None,
                max_tokens: int = 1200, model: str | None = None, allow_local: bool = True,
                timeout: float = 60, tries: int = 3) -> str:
    """allow_local=False forces the cloud model (share of voice must measure the named model)."""
    if allow_local and model is None and config.settings.llm_provider == "ollama":
        return ollama_text(prompt, system=system, temperature=min(temperature, 0.9), json_schema=json_schema)
    key = config.settings.gemini_api_key
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    body: dict = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_schema:
        body["generationConfig"]["responseMimeType"] = "application/json"
        body["generationConfig"]["responseSchema"] = json_schema
    errors = []
    for model in ([model] if model else _gemini_models()):
        r = _post(GEMINI.format(model=model, method="generateContent") + f"?key={key}", json_body=body,
                  timeout=timeout, tries=tries)
        if r.status_code == 200:
            cands = r.json().get("candidates") or []
            if not cands:
                errors.append(f"{model}: no answer (blocked: {r.json().get('promptFeedback', {}).get('blockReason', '?')})")
                continue
            parts = (cands[0].get("content") or {}).get("parts") or []
            # Thinking models return their reasoning as parts marked "thought": never count those.
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not text:
                errors.append(f"{model}: empty answer")
                continue
            return text
        msg = (r.json().get("error", {}).get("message", "") if r.headers.get("content-type", "").startswith("application/json") else "")[:120]
        errors.append(f"{model}: HTTP {r.status_code} {msg}")
        if r.status_code in (400, 401, 403):
            break
    raise LLMError("Gemini failed: " + "; ".join(errors))


def gemini_json(prompt: str, schema: dict, *, system: str = "", temperature: float = 0.2) -> dict | list:
    text = gemini_text(prompt, system=system, temperature=temperature, json_schema=schema, max_tokens=4000)
    try:
        return json.loads(text)
    except ValueError as e:
        raise LLMError(f"Gemini returned unreadable JSON: {e}") from e


def embed(texts: list[str], *, dims: int = 768, batch: int = 25, pause: float = 4.0) -> list[list[float]]:
    """Semantic vectors for grouping. Batches of 100 (API limit)."""
    key = config.settings.gemini_api_key
    if not key:
        raise LLMError("GEMINI_API_KEY is not set")
    model = config.settings.embedding_model
    out: list[list[float]] = []
    # The free tier counts every text in a batch as one request, so send small batches and
    # wait out a rate limit instead of failing the run.
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        body = {"requests": [{"model": f"models/{model}", "content": {"parts": [{"text": t}]},
                              "taskType": "CLUSTERING", "outputDimensionality": dims} for t in chunk]}
        for attempt in range(5):
            r = _post(GEMINI.format(model=model, method="batchEmbedContents") + f"?key={key}", json_body=body,
                      timeout=90, tries=1)
            if r.status_code != 429:
                break
            time.sleep(30 * (attempt + 1))
        if r.status_code != 200:
            raise LLMError(f"Embedding failed: HTTP {r.status_code}")
        out.extend(e["values"] for e in r.json()["embeddings"])
        time.sleep(pause)
    return out
