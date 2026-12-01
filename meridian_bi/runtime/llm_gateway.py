"""Model-Agnostic LLM Gateway & Reasoning/Structured-Output Adapters (M3.3).

Formats requests and parses responses dynamically according to the inferred
`ModelCapabilityProfile`:
  - Providers: `vllm`, `sglang`, `openai`, `gemini`, `anthropic`, `ollama`
  - Reasoning Protocols: `gemma4_channel`, `think_tags`, `native_thinking_api`, `json_plan_fallback`
  - Structured Output Modes: `vllm_guided_json`, `native_response_schema`, `tool_calling`, `fenced_json_repair`
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from meridian_bi.models.registry import ModelCapabilityProfile
from meridian_bi.runtime.context_packer import PackedPromptContext


SQL_OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plan": {"type": "string"},
        "sql": {"type": "string"},
        "tables_used": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
    "required": ["sql"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class StructuredSQLOutput:
    sql: str
    tables_used: tuple[str, ...] = ()
    plan: str = ""
    notes: str = ""


@dataclass(frozen=True)
class LLMGatewayResponse:
    model_id: str
    provider: str
    reasoning_protocol: str
    structured_output_mode: str
    output: StructuredSQLOutput
    reasoning_trace: str = ""
    raw_text: str = ""
    request_payload: dict[str, Any] = field(default_factory=dict)


class LLMTransport(Protocol):
    def __call__(
        self, payload: dict[str, Any], profile: ModelCapabilityProfile
    ) -> dict[str, Any]:
        ...


_GEMMA4_CHANNEL_RE = re.compile(
    r"<\|channel>thought\s*(.*?)<channel\|>", re.DOTALL | re.IGNORECASE
)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_FENCED_SQL_RE = re.compile(r"```sql\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class LLMGateway:
    """Dispatches packed prompts across any LLM provider and repairs structured JSON."""

    def __init__(
        self,
        transport: Optional[LLMTransport] = None,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._transport = transport
        self._endpoint_url = endpoint_url
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds

    def build_provider_payload(
        self,
        packed: PackedPromptContext,
        profile: ModelCapabilityProfile,
        repair_hint: Optional[str] = None,
    ) -> dict[str, Any]:
        messages = packed.render_messages()
        if repair_hint:
            messages.append({"role": "user", "content": repair_hint})

        p_low = profile.provider.lower()

        if p_low == "gemini":
            system_text = messages[0]["content"]
            user_text = "\n\n".join(m["content"] for m in messages[1:])
            payload: dict[str, Any] = {
                "provider": "gemini",
                "model": profile.model_id,
                "systemInstruction": {"parts": [{"text": system_text}]},
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generationConfig": {
                    "temperature": profile.temperature,
                    "responseMimeType": "application/json",
                    "responseSchema": SQL_OUTPUT_JSON_SCHEMA,
                },
            }
            if profile.reasoning_protocol == "native_thinking_api":
                payload["generationConfig"]["thinkingConfig"] = {
                    "thinkingBudget": profile.max_thinking_tokens
                }
            return payload

        if p_low == "anthropic":
            system_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": messages[0]["content"],
                    **(
                        {"cache_control": {"type": "ephemeral"}}
                        if profile.prefix_cache_strategy == "anthropic_cache_control"
                        else {}
                    ),
                }
            ]
            return {
                "provider": "anthropic",
                "model": profile.model_id,
                "max_tokens": 2048,
                "temperature": profile.temperature,
                "system": system_content,
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages[1:]],
                "tools": [
                    {
                        "name": "emit_sql",
                        "description": "Emit validated SQL query.",
                        "input_schema": SQL_OUTPUT_JSON_SCHEMA,
                    }
                ],
                "tool_choice": {"type": "tool", "name": "emit_sql"},
            }

        if p_low == "ollama":
            return {
                "provider": "ollama",
                "model": profile.model_id,
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                "stream": False,
                "format": "json",
                "options": {"temperature": profile.temperature},
            }

        # Default: vLLM / SGLang / OpenAI-compatible
        payload = {
            "provider": p_low,
            "model": profile.model_id,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "temperature": profile.temperature,
            "max_tokens": 1536,
        }
        if profile.structured_output_mode == "vllm_guided_json":
            payload["guided_json"] = SQL_OUTPUT_JSON_SCHEMA
        elif profile.structured_output_mode == "native_response_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "sql_output", "schema": SQL_OUTPUT_JSON_SCHEMA},
            }
        elif profile.structured_output_mode == "tool_calling":
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "emit_sql",
                        "parameters": SQL_OUTPUT_JSON_SCHEMA,
                    },
                }
            ]
        return payload

    def generate(
        self,
        packed: PackedPromptContext,
        profile: ModelCapabilityProfile,
        repair_hint: Optional[str] = None,
    ) -> LLMGatewayResponse:
        payload = self.build_provider_payload(packed, profile, repair_hint=repair_hint)
        raw_resp = self._invoke_transport(payload, profile)
        return self.parse_response(raw_resp, profile, request_payload=payload)

    def _invoke_transport(
        self, payload: dict[str, Any], profile: ModelCapabilityProfile
    ) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(payload, profile)
        if not self._endpoint_url:
            raise RuntimeError(
                "LLMGateway has no transport or endpoint_url configured."
            )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(
            self._endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def parse_response(
        self,
        raw_resp: dict[str, Any],
        profile: ModelCapabilityProfile,
        request_payload: Optional[dict[str, Any]] = None,
    ) -> LLMGatewayResponse:
        text, native_reasoning, tool_args = self._extract_text_and_tool_args(raw_resp)
        reasoning_trace = native_reasoning
        cleaned_text = text

        if profile.reasoning_protocol == "gemma4_channel":
            m = _GEMMA4_CHANNEL_RE.search(text)
            if m:
                reasoning_trace = m.group(1).strip()
                cleaned_text = _GEMMA4_CHANNEL_RE.sub("", text).strip()
        elif profile.reasoning_protocol == "think_tags":
            m = _THINK_TAG_RE.search(text)
            if m:
                reasoning_trace = m.group(1).strip()
                cleaned_text = _THINK_TAG_RE.sub("", text).strip()

        if tool_args is not None:
            parsed = tool_args
        else:
            parsed = self._parse_or_repair_json(cleaned_text)

        if not reasoning_trace and isinstance(parsed.get("plan"), str):
            reasoning_trace = parsed["plan"]

        sql = str(parsed.get("sql") or "").strip()
        tables_used = tuple(str(t) for t in parsed.get("tables_used", []) if t)
        output = StructuredSQLOutput(
            sql=sql,
            tables_used=tables_used,
            plan=str(parsed.get("plan") or ""),
            notes=str(parsed.get("notes") or ""),
        )
        return LLMGatewayResponse(
            model_id=profile.model_id,
            provider=profile.provider,
            reasoning_protocol=profile.reasoning_protocol,
            structured_output_mode=profile.structured_output_mode,
            output=output,
            reasoning_trace=reasoning_trace,
            raw_text=text,
            request_payload=request_payload or {},
        )

    def _extract_text_and_tool_args(
        self, raw_resp: dict[str, Any]
    ) -> tuple[str, str, Optional[dict[str, Any]]]:
        if "tool_input" in raw_resp and isinstance(raw_resp["tool_input"], dict):
            return "", str(raw_resp.get("reasoning", "")), raw_resp["tool_input"]
        if "choices" in raw_resp and raw_resp["choices"]:
            msg = raw_resp["choices"][0].get("message", {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                args = tool_calls[0].get("function", {}).get("arguments")
                if isinstance(args, str):
                    return content, reasoning, self._parse_or_repair_json(args)
                if isinstance(args, dict):
                    return content, reasoning, args
            return content, reasoning, None
        if "candidates" in raw_resp and raw_resp["candidates"]:
            parts = raw_resp["candidates"][0].get("content", {}).get("parts", [])
            txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            thought = "".join(p.get("text", "") for p in parts if p.get("thought"))
            return txt, thought, None
        if "content" in raw_resp and isinstance(raw_resp["content"], list):
            for block in raw_resp["content"]:
                if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
                    return "", "", block["input"]
            txt = "".join(
                b.get("text", "") for b in raw_resp["content"] if b.get("type") == "text"
            )
            return txt, "", None
        if "message" in raw_resp and isinstance(raw_resp["message"], dict):
            return str(raw_resp["message"].get("content", "")), "", None
        return str(raw_resp.get("text") or raw_resp.get("content") or ""), "", None

    def _parse_or_repair_json(self, text: str) -> dict[str, Any]:
        candidate = text.strip()
        fenced = _FENCED_JSON_RE.search(candidate)
        if fenced:
            candidate = fenced.group(1).strip()
        elif "{" in candidate and "}" in candidate:
            start = candidate.find("{")
            end = candidate.rfind("}")
            candidate = candidate[start : end + 1]

        for attempt in (
            candidate,
            re.sub(r",\s*([}\]])", r"\1", candidate),
        ):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue

        # Fallback: extract SQL from fenced ```sql block or raw SELECT/WITH statement
        sql_match = _FENCED_SQL_RE.search(text)
        if sql_match:
            return {"sql": sql_match.group(1).strip()}
        if re.match(r"^\s*(SELECT|WITH)\b", text, re.IGNORECASE):
            return {"sql": text.strip()}
        return {"sql": ""}
