# -*- coding: utf-8 -*-
"""Minimal OpenAI-compatible chat client + JSON extraction.

Environment variables (or explicit args):
  LLM_BASE_URL   e.g. https://your-gateway/v1   (default https://api.openai.com/v1)
  LLM_API_KEY    fallback: OPENAI_API_KEY
  LLM_MODEL      e.g. deepseek-v3 / qwen-max / gpt-4.1 ...
"""
import os, re, json, time
import requests


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url=None, api_key=None, model=None, timeout=180, max_retries=4):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("LLM_MODEL") or ""
        self.timeout = timeout
        self.max_retries = max_retries
        if not self.model:
            raise LLMError("LLM_MODEL is not set (pass --model or set env LLM_MODEL)")
        if not self.api_key:
            raise LLMError("No API key (set LLM_API_KEY or OPENAI_API_KEY)")

    def chat(self, messages, temperature=0.0, max_tokens=None, extra_body=None):
        url = self.base_url + "/chat/completions"
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if extra_body:
            payload.update(extra_body)
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
        last_err = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if r.status_code == 200:
                    d = r.json()
                    text = d["choices"][0]["message"]["content"]
                    usage = d.get("usage") or {}
                    if text is None:
                        raise LLMError("empty content: " + json.dumps(d)[:300])
                    return text, usage
                if r.status_code in (408, 409, 429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                else:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
            except requests.RequestException as e:
                last_err = repr(e)[:300]
            time.sleep(min(2 ** attempt, 20) + 0.5 * attempt)
        raise LLMError(f"failed after {self.max_retries} retries: {last_err}")


def extract_json(text):
    """Best-effort parse of a JSON object from an LLM reply. Returns dict or None."""
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        v = json.loads(s)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    # scan for first balanced {...}
    start = s.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = s[start:i + 1]
                    try:
                        v = json.loads(cand)
                        if isinstance(v, dict):
                            return v
                    except Exception:
                        break
        start = s.find("{", start + 1)
    return None
