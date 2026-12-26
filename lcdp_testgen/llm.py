"""LLM access layer (standard library only).

Providers
  anthropic  real LLM through the Messages API (needs ANTHROPIC_API_KEY)
  offline    deterministic *heuristic baseline*. It is NOT an LLM: it only reads the template and
             applies fixed rules. It exists so the pipeline, the validator and the tests run
             without network/API key, and as a comparison baseline in experiments.
             Never report its numbers as LLM results.
Any client implements  complete(system, messages) -> LLMResponse  and has .name / .model.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class LLMResponse:
    text: str
    usage: Dict[str, int] = field(default_factory=dict)     # input_tokens / output_tokens
    cached: bool = False


class LLMError(RuntimeError):
    pass


class GeminiClient:
    name = "gemini"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 max_tokens: int = 4096, temperature: Optional[float] = 0.0,
                 timeout: int = 120, retries: int = 3):
        self.model = model or os.environ.get("LCDP_MODEL", "gemini-3.5-flash-lite")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.retries = retries
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set")

    def _post(self, body: dict) -> dict:
        # Gemini REST API: POST /models/{model}:generateContent
        url = f"{self.base_url}/models/{self.model}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "content-type": "application/json",
                "x-goog-api-key": self.api_key,
            }
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(self, system: str, messages: List[dict]) -> LLMResponse:
        # تبدیل ساختار messages به فرمت Gemini (contents)
        contents = []
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})

        body = {
            "contents": contents,
            "system_instruction": {"parts": [{"text": system}]},
            "generationConfig": {
                "maxOutputTokens": self.max_tokens,
                "temperature": self.temperature,
            }
        }

        last = None
        for attempt in range(self.retries + 1):
            try:
                data = self._post(body)
                # استخراج متن از پاسخ Gemini
                candidates = data.get("candidates", [])
                if not candidates:
                    raise LLMError("No candidates in Gemini response")
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if p.get("text"))
                usage = data.get("usageMetadata", {})
                return LLMResponse(text, {
                    "input_tokens": usage.get("promptTokenCount", 0),
                    "output_tokens": usage.get("candidatesTokenCount", 0)
                })
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                last = f"HTTP {e.code}: {detail[:300]}"
                if e.code not in (408, 429, 500, 502, 503):
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                last = str(e)
            time.sleep(min(2 ** attempt, 20))
        raise LLMError(f"Gemini API call failed: {last}")


# ------------------------------------------------------------------ anthropic
class AnthropicClient:
    name = "anthropic"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: str = "https://api.anthropic.com", max_tokens: int = 4096,
                 temperature: Optional[float] = 0.0, timeout: int = 120, retries: int = 3):
        self.model = model or os.environ.get("LCDP_MODEL", "claude-sonnet-5-5")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.base_url, self.max_tokens = base_url.rstrip("/"), max_tokens
        self.temperature, self.timeout, self.retries = temperature, timeout, retries
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + "/v1/messages", data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"content-type": "application/json", "x-api-key": self.api_key,
                     "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(self, system: str, messages: List[dict]) -> LLMResponse:
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system, "messages": messages}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        last = None
        for attempt in range(self.retries + 1):
            try:
                data = self._post(body)
                text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
                u = data.get("usage", {})
                return LLMResponse(text, {"input_tokens": u.get("input_tokens", 0),
                                          "output_tokens": u.get("output_tokens", 0)})
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                last = f"HTTP {e.code}: {detail[:300]}"
                if e.code == 400 and "temperature" in detail and "temperature" in body:
                    del body["temperature"]                      # some models reject the parameter
                    continue
                if e.code not in (408, 429, 500, 502, 503, 529):
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                last = str(e)
            time.sleep(min(2 ** attempt, 20))
        raise LLMError(f"Anthropic API call failed: {last}")


# -------------------------------------------------------------------- offline
_TXT = {
    "fa": {"valid": "مسیر اصلی با مقادیر معتبر", "valid_r": "همهٔ ورودی‌ها از پیشنهاد قالب انتخاب شده‌اند.",
           "bin": "مقدار مرزی {v} برای {f}", "bin_r": "مقدار {v} برای {f} روی لبهٔ محدودیت است؛ داخل دامنه است: {inside}.",
           "inv": "مقدار نامعتبر برای {f}", "inv_r": "مقدار {v!r} برای {f} باید توسط فرم رد شود."},
    "en": {"valid": "Happy path with valid values", "valid_r": "Every input is taken from the template suggestions.",
           "bin": "Boundary value {v} for {f}", "bin_r": "{v} for {f} sits on a constraint edge; inside path domain: {inside}.",
           "inv": "Invalid value for {f}", "inv_r": "{v!r} for {f} must be refused by the form."},
}


class OfflineClient:
    """Rule-based baseline: suggested values -> valid, boundaryValues -> boundary, type clash -> invalid."""
    name, model = "offline-heuristic", "heuristic-v1"

    def __init__(self, max_cases: int = 12):
        self.max_cases = max_cases

    @staticmethod
    def _base(f):
        if f["suggestedValues"]:
            return f["suggestedValues"][0]
        t = f["type"].lower()
        if t == "enum":
            return (f["declaredValues"] or ["?"])[0]
        if t == "boolean":
            return True
        if t in ("long", "int", "integer", "double", "float", "decimal", "number"):
            return 1
        return f"TEST-{f['instance']}"

    @staticmethod
    def _bad(f):
        t = f["type"].lower()
        if t == "enum":
            return "NOT_AN_ALLOWED_VALUE"
        if t == "boolean":
            return "maybe"
        if t in ("long", "int", "integer", "double", "float", "decimal", "number"):
            return "not-a-number"
        return None

    def complete(self, system: str, messages: List[dict]) -> LLMResponse:
        if len(messages) > 1:                         # feedback turn: a heuristic cannot repair anything
            return LLMResponse(json.dumps({"cases": []}))
        m = re.search(r"<template>\n(.*?)\n</template>", messages[0]["content"], re.S)
        t = json.loads(m.group(1))
        tx = _TXT["fa" if "Persian" in system else "en"]
        fields = t["fields"]
        base = {f["instance"]: self._base(f) for f in fields}
        out = t["derivedOutputs"]
        valid = {"intent": "valid", "title": tx["valid"], "inputs": dict(base),
                 "expectedOutcome": "completes_on_path", "expectedOutputs": out, "rationale": tx["valid_r"]}
        bounds, invalids = [], []
        for f in fields:
            for b in f["boundaryValues"]:
                if b["value"] == base[f["instance"]]:
                    continue
                ins = dict(base)
                ins[f["instance"]] = b["value"]
                bounds.append({"intent": "boundary", "title": tx["bin"].format(v=b["value"], f=f["instance"]),
                               "inputs": ins,
                               "expectedOutcome": "completes_on_path" if b["inside"] else "diverges_from_path",
                               "expectedOutputs": out if b["inside"] else {},
                               "rationale": tx["bin_r"].format(v=b["value"], f=f["instance"], inside=b["inside"])})
            bad = self._bad(f)
            if bad is not None:
                ins = dict(base)
                ins[f["instance"]] = bad
                invalids.append({"intent": "invalid", "title": tx["inv"].format(f=f["instance"]), "inputs": ins,
                                 "expectedOutcome": "rejected_by_form", "rejectedField": f["instance"],
                                 "expectedOutputs": {}, "rationale": tx["inv_r"].format(v=bad, f=f["instance"])})
        cases, i = [valid], 0
        while len(cases) < self.max_cases and (i < len(bounds) or i < len(invalids)):
            for pool in (bounds, invalids):
                if i < len(pool) and len(cases) < self.max_cases:
                    cases.append(pool[i])
            i += 1
        for n, c in enumerate(cases, start=1):
            c["id"] = f"C{n}"
        return LLMResponse(json.dumps({"cases": cases}, ensure_ascii=False))


# ---------------------------------------------------------------------- cache
class CachedClient:
    """Disk cache keyed by (provider, model, system, messages): reruns are free and reproducible."""

    def __init__(self, inner, cache_dir):
        self.inner, self.dir = inner, pathlib.Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name, self.model = inner.name, inner.model

    def complete(self, system, messages):
        key = hashlib.sha256(json.dumps([self.name, self.model, system, messages],
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        p = self.dir / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return LLMResponse(d["text"], d.get("usage", {}), cached=True)
        r = self.inner.complete(system, messages)
        p.write_text(json.dumps({"provider": self.name, "model": self.model, "system": system,
                                 "messages": messages, "text": r.text, "usage": r.usage},
                                ensure_ascii=False, indent=1), encoding="utf-8")
        return r


def make_client(provider: str, model: Optional[str] = None, cache_dir=None, temperature: Optional[float] = 0.0,
                max_cases: int = 12):
    if provider == "offline":
        c = OfflineClient(max_cases)
    elif provider == "anthropic":
        c = AnthropicClient(model=model, temperature=temperature)
    elif provider == "gemini":
        c = GeminiClient(model=model, temperature=temperature)
    else:
        raise LLMError(f"unknown provider {provider!r}")
    return CachedClient(c, cache_dir) if cache_dir else c
