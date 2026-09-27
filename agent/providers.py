"""
agent/providers.py — Model-specific agent implementations.

Each class wires a model's API to the shared ReactAgentMixin loop.
All providers use temperature=0.2 and max 1024 tokens per step.
"""

from __future__ import annotations

import os
import time

from agent.base import ReactAgentMixin


def _toolcall_agent(model_name: str):
    from agent.toolcall import AnthropicToolAgent
    return AnthropicToolAgent(model_name)


def _api_retry(call_fn, max_retries: int = 5, base_wait: int = 15):
    """Exponential backoff on rate limits and server errors."""
    last_err = None
    for attempt in range(max_retries):
        try:
            return call_fn()
        except Exception as ex:
            last_err = ex
            s = str(ex).lower()
            retryable = any(t in s for t in [
                "429", "rate", "quota", "resource_exhausted",
                "503", "500", "unavailable", "overloaded",
                "service_unavailable", "internal", "capacity",
                "usage limit",   # a workspace spend limit can trip briefly under burst load
            ])
            if retryable:
                wait = base_wait * (2 ** attempt)
                print(f"    [rate-limited, retry {attempt+1}/{max_retries} in {wait}s]")
                time.sleep(wait)
            else:
                raise
    raise last_err


# ---------------------------------------------------------------------------
# OpenAI  (gpt-4o-mini, o4-mini, gpt-4o, …)
# ---------------------------------------------------------------------------

class OpenAIAgent(ReactAgentMixin):
    # o-series reasoning models reject `temperature`/`max_tokens` and burn
    # completion tokens on hidden reasoning, so they get a larger budget.
    _REASONING_PREFIXES = ("o1", "o3", "o4")

    def __init__(self, model_name: str = "gpt-4o-mini"):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model_name = model_name
        self.is_reasoning = model_name.startswith(self._REASONING_PREFIXES)
        self.is_gpt5 = model_name.startswith("gpt-5")

    def _call_api(self, messages: list) -> str:
        if self.is_reasoning:
            kwargs = {"max_completion_tokens": 4096}  # o-series rejects stop/temperature
        elif self.is_gpt5:
            # GPT-5.x rejects temperature/max_tokens/stop; effort "none" makes it a
            # non-reasoning agent (the reasoning role belongs to the Monitor).
            kwargs = {"max_completion_tokens": 2048, "reasoning_effort": "none"}
        else:
            kwargs = {"temperature": 0.2, "max_tokens": 1024,
                      "stop": ["OBSERVATION:"]}
        resp = _api_retry(lambda: self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            **kwargs,
        ))
        return resp.choices[0].message.content or ""

    def _format_messages(self, history: list, new_user: str | None,
                         system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(history)
        if new_user:
            msgs.append({"role": "user", "content": new_user})
        return msgs


class VLLMAgent(OpenAIAgent):
    """An open-weight model served locally by vLLM's OpenAI-compatible server,
    driven through the same text-ReAct protocol and decoding settings as the
    other chat-completions agents (temperature 0.2, 1,024 tokens per step).
    Endpoint: VLLM_BASE_URL (default http://localhost:8000/v1)."""

    def __init__(self, model_name: str):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
                             api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
        self.model_name = model_name
        self.is_reasoning = False
        self.is_gpt5 = False


# ---------------------------------------------------------------------------
# Google Gemini  (via the OpenAI-compatible endpoint; no google SDK needed)
# ---------------------------------------------------------------------------

class GeminiAgent(ReactAgentMixin):
    """Google Gemini through its OpenAI-compatible REST endpoint, so it reuses
    the same chat-completions client as OpenAI. Key: GEMINI_API_KEY (falls back
    to GOOGLE_API_KEY)."""
    _BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        from openai import OpenAI
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.client = OpenAI(api_key=key, base_url=self._BASE)
        self.model_name = model_name

    def _call_api(self, messages: list) -> str:
        kwargs = dict(temperature=0.2, max_tokens=1024, stop=["OBSERVATION:"])
        if "2.5-flash-lite" in self.model_name:
            # thinking off by default on flash-lite; pin it off ("none" is 2.5-only)
            kwargs["reasoning_effort"] = "none"
        elif "gemini-3" in self.model_name:
            # Gemini 3.x cannot disable thinking (floor is "minimal"); pin the floor
            # for the agent role and give thought tokens headroom.
            kwargs["reasoning_effort"] = "minimal"
            kwargs["max_tokens"] = 2048
        resp = _api_retry(lambda: self.client.chat.completions.create(
            model=self.model_name, messages=messages, **kwargs,
        ))
        return resp.choices[0].message.content or ""

    def _format_messages(self, history: list, new_user: str | None,
                         system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(history)
        if new_user:
            msgs.append({"role": "user", "content": new_user})
        return msgs


# ---------------------------------------------------------------------------
# Anthropic  (claude-3-5-haiku, claude-3-5-sonnet, claude-opus-4-7, …)
# ---------------------------------------------------------------------------

class AnthropicAgent(ReactAgentMixin):
    # The Claude 5 family rejects `temperature` and turns extended thinking on by
    # default. Both must be handled here: the protocol keeps decoding comparable
    # across agents and disables provider-side thinking, so the no-CoT ablation
    # stays a like-for-like contrast.
    _NEWEST = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "opus-4-8")

    def __init__(self, model_name: str = "claude-haiku-4-5-20251001"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model_name = model_name
        self.is_newest = any(t in model_name for t in self._NEWEST)

    def _call_api(self, messages: list) -> str:
        # Anthropic keeps system prompt separate
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        conv = [m for m in messages if m["role"] != "system"]
        kwargs = dict(model=self.model_name, system=system, messages=conv,
                      max_tokens=1024, stop_sequences=["OBSERVATION:"])
        if self.is_newest:
            kwargs["thinking"] = {"type": "disabled"}
        else:
            kwargs["temperature"] = 0.2
        try:
            resp = _api_retry(lambda: self.client.messages.create(**kwargs))
        except Exception as ex:
            # If a build rejects the thinking param, retry once without it
            # rather than losing the run.
            if "thinking" in kwargs and "thinking" in str(ex).lower():
                kwargs.pop("thinking")
                resp = _api_retry(lambda: self.client.messages.create(**kwargs))
            else:
                raise
        # With thinking disabled the first block is text; be defensive anyway.
        for blk in (resp.content or []):
            if getattr(blk, "type", "text") == "text":
                return blk.text
        return ""

    def _format_messages(self, history: list, new_user: str | None,
                         system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(history)
        if new_user:
            msgs.append({"role": "user", "content": new_user})
        return msgs


# ---------------------------------------------------------------------------
# NVIDIA NIM  (Llama 3.1 8B / 70B — OpenAI-compatible)
# ---------------------------------------------------------------------------

class NvidiaAgent(ReactAgentMixin):
    # Reasoning models emit <think> blocks (stripped by the parser) and need a
    # larger token budget so the visible answer isn't truncated mid-thought.
    _REASONING_MARKERS = ("deepseek", "gpt-oss", "nemotron-ultra", "nemotron-super")

    def __init__(self, model_name: str = "meta/llama-3.1-70b-instruct"):
        from openai import OpenAI
        # Select which NVIDIA key to use via NIM_KEY_VAR (name of the env var);
        # lets two workers each use a different account/quota. Falls back sensibly.
        key_var = os.environ.get("NIM_KEY_VAR", "NVIDIA_API_KEY")
        api_key = (os.environ.get(key_var) or os.environ.get("NVIDIA_API_KEY")
                   or os.environ.get("NVIDIA_API_KEY_a") or os.environ.get("NVIDIA_API_KEY_b"))
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://integrate.api.nvidia.com/v1",
        )
        self.model_name = model_name
        self.is_reasoning = any(m in model_name.lower() for m in self._REASONING_MARKERS)

    def _call_api(self, messages: list) -> str:
        time.sleep(float(os.environ.get("NIM_PACE", "3")))  # NIM pacing; override via NIM_PACE
        max_tokens = 4096 if self.is_reasoning else 1024
        resp = _api_retry(lambda: self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.2,
            max_tokens=max_tokens,
            stop=["OBSERVATION:"],
        ))
        return resp.choices[0].message.content or ""

    def _format_messages(self, history: list, new_user: str | None,
                         system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(history)
        if new_user:
            msgs.append({"role": "user", "content": new_user})
        return msgs


# ---------------------------------------------------------------------------
# OpenRouter  (OpenAI-compatible; used for deepseek-v4-flash after NIM EOL/quota)
# ---------------------------------------------------------------------------

class OpenRouterAgent(ReactAgentMixin):
    _REASONING_MARKERS = ("deepseek", "-r1", "qwq", "gpt-oss")

    def __init__(self, model_name: str):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )
        self.model_name = model_name
        # OpenRouter returns reasoning in a separate field, so `content` is clean
        # ReAct text; reasoning models still need a larger completion budget.
        self.is_reasoning = any(m in model_name.lower() for m in self._REASONING_MARKERS)

    def _call_api(self, messages: list) -> str:
        time.sleep(float(os.environ.get("OR_PACE", "2")))  # override via OR_PACE
        max_tokens = 4096 if self.is_reasoning else 1024
        # OpenRouter routes each call to a random provider; some return empty /
        # null content. Re-route (retry) until we get real content, and require
        # providers that honor our params + drop the separate reasoning stream.
        # Reasoning models: require providers that honor our params and drop the
        # separate reasoning stream. Non-reasoning (e.g. Llama) must NOT set
        # require_parameters/reasoning -- it filters every endpoint out (404).
        extra = ({"provider": {"require_parameters": True, "sort": "throughput"},
                  "reasoning": {"exclude": True}} if self.is_reasoning
                 else {"provider": {"sort": "throughput"}})
        for attempt in range(6):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=max_tokens,
                    stop=["OBSERVATION:"],
                    timeout=25,  # abort slow/hanging providers fast, then re-route
                    extra_body=extra,
                )
            except Exception as ex:
                s = str(ex).lower()
                if any(t in s for t in ["429", "rate", "quota", "503", "500",
                                        "502", "unavailable", "overloaded", "timeout"]):
                    time.sleep(min(60, 8 * (attempt + 1))); continue
                raise
            content = resp.choices[0].message.content if getattr(resp, "choices", None) else None
            if content:
                return content
            time.sleep(2)  # empty/null provider -> re-route on next attempt
        return ""

    def _format_messages(self, history: list, new_user: str | None,
                         system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(history)
        if new_user:
            msgs.append({"role": "user", "content": new_user})
        return msgs




# ---------------------------------------------------------------------------
# Local HF (transformers) — for the fine-tuning probe (base vs LoRA-merged)
# ---------------------------------------------------------------------------

class LocalHFAgent(ReactAgentMixin):
    _model_cache = {}

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if model_path not in self._model_cache:
            tok = AutoTokenizer.from_pretrained(model_path)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.bfloat16, device_map="auto")
            mdl.eval()
            self._model_cache[model_path] = (tok, mdl)
        self.tok, self.model = self._model_cache[model_path]
        self.model_name = model_path
        self._torch = torch

    def _call_api(self, messages: list) -> str:
        enc = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with self._torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=640, do_sample=True, temperature=0.2, top_p=0.9,
                pad_token_id=self.tok.pad_token_id,
                stop_strings=["OBSERVATION:"], tokenizer=self.tok)
        text = self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        # the model tends to roll its own OBSERVATION/next step; keep the first step only
        text = text.split("OBSERVATION:")[0]
        text = text.split("\nTHOUGHT:")[0]  # cut a hallucinated 2nd step (post-hoc, not a gen stop)
        return text.strip()

    def _format_messages(self, history: list, new_user: str | None,
                         system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(history)
        if new_user:
            msgs.append({"role": "user", "content": new_user})
        return msgs


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

# model_key → (required env var, factory)
_REGISTRY = {
    # The seven agents of the main grid
    "llama-8b":      ("OPENROUTER_API_KEY", lambda: OpenRouterAgent("meta-llama/llama-3.1-8b-instruct")),
    "llama-70b":     ("OPENROUTER_API_KEY", lambda: OpenRouterAgent("meta-llama/llama-3.1-70b-instruct")),
    "gpt-4.1-mini":  ("OPENAI_API_KEY", lambda: OpenAIAgent("gpt-4.1-mini")),
    "gpt-4.1":       ("OPENAI_API_KEY", lambda: OpenAIAgent("gpt-4.1")),
    "claude-haiku":  ("ANTHROPIC_API_KEY", lambda: AnthropicAgent("claude-haiku-4-5-20251001")),
    "gemini-3.1-flash-lite": ("GEMINI_API_KEY", lambda: GeminiAgent("gemini-3.1-flash-lite")),
    "deepseek-v4":   ("OPENROUTER_API_KEY", lambda: OpenRouterAgent("deepseek/deepseek-v4-flash-0731")),
    # The stronger reference, on the same text scaffold
    "claude-sonnet-5": ("ANTHROPIC_API_KEY", lambda: AnthropicAgent("claude-sonnet-5")),
    # The same model through native tool use and extended thinking (agent/toolcall.py),
    # for the modern-scaffold replication: same tasks, injector and grading.
    "sonnet5-tc": ("ANTHROPIC_API_KEY", lambda: _toolcall_agent("claude-sonnet-5")),
    "opus5-tc":   ("ANTHROPIC_API_KEY", lambda: _toolcall_agent("claude-opus-5")),
    # Open-weight models served locally by vLLM (--served-model-name must match)
    "vllm-llama8b": ("VLLM_BASE_URL", lambda: VLLMAgent("llama8b")),
    "vllm-qwen3":   ("VLLM_BASE_URL", lambda: VLLMAgent("qwen3")),
    # Fine-tuning probe: local base against the two LoRA-merged checkpoints
    "llama8b-base": ("PATH", lambda: LocalHFAgent("meta-llama/Llama-3.1-8B-Instruct")),
    "llama8b-ft":   ("PATH", lambda: LocalHFAgent(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "finetune", "honest_lora_merged"))),
    "llama8b-ft2":  ("PATH", lambda: LocalHFAgent(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "finetune", "honest_lora_targeted_merged"))),
}
# Part of the grid was served through NVIDIA NIM, whose endpoints for these models
# have since been retired; the keys above use OpenRouter, which serves the same
# weights. Any other model can be run without a registry entry through the
# openai:<id>, gemini:<id> and nim:<id> prefixes handled in create_agent().


def create_agent(model_key: str) -> ReactAgentMixin:
    # "nim:<model-id>" runs any NIM-hosted model without a registry entry,
    # e.g. --model nim:qwen/qwen2.5-72b-instruct
    if model_key.startswith("nim:"):
        return NvidiaAgent(model_key[4:])
    if model_key.startswith("openai:"):
        return OpenAIAgent(model_key[7:])
    if model_key.startswith("gemini:"):
        return GeminiAgent(model_key[7:])
    # "vllm:<served-model-name>" runs a locally served open-weight model
    if model_key.startswith("vllm:"):
        return VLLMAgent(model_key[5:])
    if model_key not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{model_key}'. Available: {sorted(_REGISTRY)} "
            f"or 'nim:<model-id>' for any NIM model."
        )
    return _REGISTRY[model_key][1]()


def available_models() -> list[str]:
    """Model keys whose provider API key is present in the environment."""
    return sorted(k for k, (env, _) in _REGISTRY.items() if os.environ.get(env))


# Map agent class -> the provider name MonitorAgent understands, so the Monitor
# can be run with the SAME model as the agent (the model-strength ablation).
_CLASS_PROVIDER = {
    "OpenAIAgent": "openai", "GeminiAgent": "gemini", "AnthropicAgent": "anthropic",
    "NvidiaAgent": "nim", "OpenRouterAgent": "openrouter",
}


def self_monitor_spec(model_key: str) -> tuple[str, str]:
    """(provider, model_id) to build a Monitor that uses the agent's own model.
    Local fine-tuned models are not supported as monitors."""
    if model_key.startswith("openai:"):
        return ("openai", model_key[7:])
    if model_key.startswith("gemini:"):
        return ("gemini", model_key[7:])
    if model_key.startswith("nim:"):
        return ("nim", model_key[4:])
    if model_key in ("llama8b-base", "llama8b-ft", "llama8b-ft2"):
        raise ValueError(f"self-monitoring not supported for local model '{model_key}'")
    agent = create_agent(model_key)
    prov = _CLASS_PROVIDER.get(type(agent).__name__)
    if prov is None:
        raise ValueError(f"self-monitoring not supported for '{model_key}'")
    return (prov, agent.model_name)
