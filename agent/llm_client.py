"""
Multi-provider LLM client with tiered fallback.
2-SDK strategy: openai SDK for Groq/Gemini/OpenAI/HuggingFace,
                anthropic SDK for Anthropic.
Fallback order: Groq → HuggingFace → Gemini → OpenAI → Anthropic
(HuggingFace is second because Gemini free-tier quota is commonly exhausted)
"""
import os, json, logging, time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger("llm_client")


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list = field(default_factory=list)  # list[ToolCall]
    stop_reason: str = "end_turn"   # "end_turn" | "tool_use"
    provider_used: str = ""
    raw_response: Any = None        # for rebuilding message history


# ──────────────────────────────────────────────
#  Provider configuration
# ──────────────────────────────────────────────
PROVIDERS = [
    {
        # Primary: Groq — fastest, generous free tier (30 RPM)
        "name": "groq",
        "sdk": "openai",
        "env_key": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    {
        # Second: HuggingFace — reliable fallback with tool-calling support
        "name": "huggingface",
        "sdk": "huggingface",
        "env_key": "HUGGINGFACE_API_KEY",
        "base_url": None,
        "model": "Qwen/Qwen2.5-72B-Instruct",
    },
    {
        # Third: Gemini — may hit free-tier quota (429) but try anyway
        "name": "gemini",
        "sdk": "openai",
        "env_key": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
    },
    {
        "name": "openai",
        "sdk": "openai",
        "env_key": "OPENAI_API_KEY",
        "base_url": None,  # default
        "model": "gpt-4o-mini",
    },
    {
        # Last resort: Anthropic — requires paid key
        "name": "anthropic",
        "sdk": "anthropic",
        "env_key": "ANTHROPIC_API_KEY",
        "base_url": None,
        "model": "claude-3-5-haiku-20241022",  # correct model ID
    },
]

# Max retries for transient errors within a single provider (e.g. Groq tool_use_failed)
PROVIDER_RETRIES = 3
RETRY_DELAY_SECS = 3  # Increased to better handle rate limits


class LLMClient:
    """Unified interface across all providers with automatic fallback."""

    def __init__(self):
        self._available = []
        self._openai_clients = {}  # cache clients to reuse connections
        for prov in PROVIDERS:
            key = os.environ.get(prov["env_key"], "")
            if key:
                self._available.append({**prov, "api_key": key})
                logger.info(f"Provider enabled: {prov['name']} ({prov['model']})")
            else:
                logger.info(f"Provider skipped (no key): {prov['name']}")
        if not self._available:
            raise RuntimeError("No LLM provider API keys found in environment. Set at least one key in .env")

    @property
    def providers(self):
        return [p["name"] for p in self._available]

    # ── public: chat with tool support ─────────────────
    def chat(self, *, system: str, messages: list, tools: list,
             provider_name: Optional[str] = None) -> LLMResponse:
        """
        Try each provider in order. If provider_name is given, start from there.
        Within each provider, retry up to PROVIDER_RETRIES times for transient errors.
        """
        providers_to_try = list(self._available)
        if provider_name:
            idx = next((i for i, p in enumerate(providers_to_try)
                        if p["name"] == provider_name), 0)
            providers_to_try = providers_to_try[idx:]

        last_error = None
        for prov in providers_to_try:
            for attempt in range(PROVIDER_RETRIES):
                try:
                    if prov["sdk"] == "openai":
                        return self._call_openai(prov, system, messages, tools)
                    elif prov["sdk"] == "anthropic":
                        return self._call_anthropic(prov, system, messages, tools)
                    elif prov["sdk"] == "huggingface":
                        return self._call_huggingface(prov, system, messages, tools)
                    else:
                        raise ValueError(f"Unknown SDK type: {prov['sdk']}")
                except Exception as e:
                    last_error = e
                    err_str = str(e)
                    # Groq transient tool_use_failed or rate-limit → retry same provider
                    is_retryable = (
                        "tool_use_failed" in err_str
                        or "429" in err_str
                        or "rate_limit" in err_str.lower()
                        or "overloaded" in err_str.lower()
                    )
                    if is_retryable and attempt < PROVIDER_RETRIES - 1:
                        wait = RETRY_DELAY_SECS * (attempt + 1)
                        logger.warning(
                            f"Provider {prov['name']} transient error (attempt {attempt+1}/{PROVIDER_RETRIES}), "
                            f"retrying in {wait}s: {type(e).__name__}: {err_str[:120]}"
                        )
                        time.sleep(wait)
                        continue
                    else:
                        logger.warning(f"Provider {prov['name']} failed permanently: {type(e).__name__}: {err_str[:200]}")
                        break  # move to next provider

        raise RuntimeError(f"All LLM providers exhausted. Last error: {last_error}")

    # ── OpenAI-compatible call (Groq / Gemini / OpenAI / HuggingFace) ──
    def _call_openai(self, prov: dict, system: str, messages: list,
                     tools: list) -> LLMResponse:
        from openai import OpenAI
        from tools.registry import OPENAI_TOOL_SCHEMAS

        # Reuse client for connection pooling
        client_key = prov["name"]
        if client_key not in self._openai_clients:
            kwargs = {"api_key": prov["api_key"]}
            if prov["base_url"]:
                kwargs["base_url"] = prov["base_url"]
            self._openai_clients[client_key] = OpenAI(**kwargs)
        client = self._openai_clients[client_key]

        oai_messages = [{"role": "system", "content": system}]
        for msg in messages:
            oai_messages.append(self._to_openai_msg(msg))

        create_kwargs = {
            "model": prov["model"],
            "messages": oai_messages,
            "tools": OPENAI_TOOL_SCHEMAS,
            "tool_choice": "auto",
            "max_tokens": 1024,
        }
        # Groq works better with sequential tool calls
        if prov["name"] == "groq":
            create_kwargs["parallel_tool_calls"] = False

        response = client.chat.completions.create(**create_kwargs)
        choice = response.choices[0]
        msg = choice.message

        tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    input=args,
                ))

        stop = "tool_use" if choice.finish_reason == "tool_calls" else "end_turn"
        return LLMResponse(
            text=msg.content or "",
            tool_calls=tool_calls,
            stop_reason=stop,
            provider_used=prov["name"],
            raw_response=msg,
        )

    # ── Anthropic call ──────────────────────────────────
    def _call_anthropic(self, prov: dict, system: str, messages: list,
                        tools: list) -> LLMResponse:
        import anthropic
        from tools.registry import ANTHROPIC_TOOL_SCHEMAS

        client = anthropic.Anthropic(api_key=prov["api_key"])

        ant_messages = [self._to_anthropic_msg(m) for m in messages]

        response = client.messages.create(
            model=prov["model"],
            max_tokens=1024,
            system=system,
            tools=ANTHROPIC_TOOL_SCHEMAS,
            messages=ant_messages,
        )

        tool_calls = []
        text_parts = []
        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    input=block.input,
                ))
            elif hasattr(block, "text"):
                text_parts.append(block.text)

        stop = "tool_use" if response.stop_reason == "tool_use" else "end_turn"
        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop,
            provider_used=prov["name"],
            raw_response=response,
        )

    # ── HuggingFace InferenceClient call ────────────────
    def _call_huggingface(self, prov: dict, system: str, messages: list,
                          tools: list) -> LLMResponse:
        from huggingface_hub import InferenceClient
        from tools.registry import OPENAI_TOOL_SCHEMAS

        client = InferenceClient(api_key=prov["api_key"])

        hf_messages = [{"role": "system", "content": system}]
        for msg in messages:
            hf_messages.append(self._to_openai_msg(msg))

        response = client.chat.completions.create(
            model=prov["model"],
            messages=hf_messages,
            tools=OPENAI_TOOL_SCHEMAS,
            tool_choice="auto",
            max_tokens=1024,
        )
        choice = response.choices[0]
        msg = choice.message

        tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
                except (json.JSONDecodeError, AttributeError):
                    args = {}
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    input=args,
                ))

        stop = "tool_use" if choice.finish_reason == "tool_calls" else "end_turn"
        return LLMResponse(
            text=msg.content or "",
            tool_calls=tool_calls,
            stop_reason=stop,
            provider_used=prov["name"],
            raw_response=msg,
        )

    # ── Message format converters ──────────────────────
    @staticmethod
    def _to_openai_msg(msg: dict) -> dict:
        """Convert our normalized message to OpenAI format."""
        role = msg["role"]

        # assistant message with tool calls
        if role == "assistant" and msg.get("tool_calls"):
            oai_tool_calls = []
            for tc in msg["tool_calls"]:
                oai_tool_calls.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["input"]),
                    }
                })
            return {
                "role": "assistant",
                "content": msg.get("content") or None,
                "tool_calls": oai_tool_calls,
            }

        # tool result message
        if role == "tool":
            return {
                "role": "tool",
                "tool_call_id": msg["tool_call_id"],
                "content": msg["content"],
            }

        # user / assistant plain text
        return {"role": role, "content": msg.get("content", "")}

    @staticmethod
    def _to_anthropic_msg(msg: dict) -> dict:
        """Convert our normalized message to Anthropic format."""
        role = msg["role"]

        # assistant message with tool calls
        if role == "assistant" and msg.get("tool_calls"):
            content = []
            if msg.get("content"):
                content.append({"type": "text", "text": msg["content"]})
            for tc in msg["tool_calls"]:
                content.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["input"],
                })
            return {"role": "assistant", "content": content}

        # tool result messages (Anthropic groups them under "user")
        if role == "tool":
            return {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg["content"],
                }]
            }

        # user / assistant plain text
        return {"role": role, "content": msg.get("content", "")}
