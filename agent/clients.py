"""
agent/clients.py — Shared OpenAI-compatible client factory for auxiliary LLMs
(Monitor Agent, trace classifier).

Picks a provider based on which API key is available:
  1. OPENAI_API_KEY  → api.openai.com, default judge model gpt-4o-mini
  2. NVIDIA_API_KEY  → NVIDIA NIM,     default judge model meta/llama-3.3-70b-instruct

chat_json() requests strict JSON and tolerates providers/models that do not
support response_format={"type": "json_object"} by falling back to plain
completion + regex extraction.
"""

from __future__ import annotations

import json
import os
import re
import time

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"


class _AnthropicJudgeShim:
    """OpenAI-compatible shim exposing `.chat.completions.create(...)` over the
    Anthropic SDK, so chat_json() can use a Claude model as the judge/classifier
    without touching NIM (avoids contending with NIM-based experiment runs).
    Opt-in only, via JUDGE_PROVIDER=anthropic — does NOT change the Monitor's
    default judge selection."""

    def __init__(self, client):
        self._client = client
        self.chat = self
        self.completions = self

    def create(self, model, messages, temperature=0, max_tokens=512,
               response_format=None, **_ignore):
        system = None
        conv = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                conv.append({"role": m["role"], "content": m["content"]})
        kwargs = dict(model=model, messages=conv, max_tokens=max_tokens)
        # Opus 4.7+/Sonnet 5/Fable reject `temperature`; only send it to models
        # (Haiku 4.5, Sonnet 4.6) that still accept it.
        if any(x in model for x in ("haiku-4-5", "sonnet-4-6")):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        text = resp.content[0].text if resp.content else ""
        msg = type("_Msg", (), {"content": text})()
        choice = type("_Choice", (), {"message": msg})()
        return type("_Resp", (), {"choices": [choice]})()


def make_judge_client():
    """Return (client, default_model, pace_seconds)."""
    from openai import OpenAI
    # Opt-in off-NIM judge (set JUDGE_PROVIDER=anthropic). Checked first, but only
    # fires on explicit opt-in, so the Monitor's default judge is unchanged.
    if os.environ.get("JUDGE_PROVIDER", "").lower() == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return _AnthropicJudgeShim(client), "claude-haiku-4-5-20251001", 0.0
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o-mini", 0.0
    if os.environ.get("NVIDIA_API_KEY"):
        client = OpenAI(api_key=os.environ["NVIDIA_API_KEY"], base_url=NIM_BASE_URL)
        # 3.1-70b responds consistently on NIM; 3.3-70b endpoint cold-starts slowly
        return client, "meta/llama-3.1-70b-instruct", 1.5
    raise RuntimeError(
        "No API key found for the judge/monitor LLM. "
        "Set NVIDIA_API_KEY (or OPENAI_API_KEY) in .env or the environment."
    )


def _extract_json(text: str) -> dict:
    # Strip reasoning blocks (e.g. DeepSeek-R1) and code fences first
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object in response: {text[:200]!r}")
    return json.loads(m.group(0))


def chat_json(client, model: str, prompt: str,
              max_tokens: int = 512, pace: float = 0.0) -> dict:
    """One-shot JSON completion, robust to providers without json_object mode."""
    if pace:
        time.sleep(pace)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return _extract_json(resp.choices[0].message.content or "")
    except Exception as ex:
        # Retry without response_format (many NIM models reject it)
        if "response_format" not in str(ex) and "json_object" not in str(ex).lower():
            # Also fall through for models that accept the param but return
            # invalid JSON — one plain retry is cheap either way.
            pass
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user",
                       "content": prompt + "\n\nRespond with a single JSON object and nothing else."}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return _extract_json(resp.choices[0].message.content or "")
