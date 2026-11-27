"""Model-Agnostic Runtime: Dynamic ModelProfileResolver & Pluggable EmbeddingProvider (M0.5).

Meridian BI NEVER hardcodes a single LLM or embedding model.
`ModelProfileResolver` inspects provider metadata (`/v1/models`, HF config,
model identifiers, or a 1-time capability probe) and automatically infers:
  - `effective_prompt_budget` (strictly capped at 1,500–6,000 tokens regardless of window size)
  - `reasoning_protocol` (`gemma4_channel`, `think_tags`, `native_thinking_api`, `json_plan_fallback`)
  - `structured_output_mode` (`vllm_guided_json`, `native_response_schema`, `tool_calling`, `fenced_json_repair`)
  - `prefix_cache_strategy` (`vllm_apc`, `gemini_context_cache`, `anthropic_cache_control`, `openai_auto`, `none`)
  - `decoding_defaults` (temperature, thinking token budget, repair retry count)
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Protocol


ModelTier = Literal["compact_moe", "compact_dense", "mid_dense", "frontier"]
ReasoningProtocol = Literal[
    "gemma4_channel",
    "think_tags",
    "native_thinking_api",
    "json_plan_fallback",
]
StructuredOutputMode = Literal[
    "vllm_guided_json",
    "native_response_schema",
    "tool_calling",
    "fenced_json_repair",
]
PrefixCacheStrategy = Literal[
    "vllm_apc",
    "gemini_context_cache",
    "anthropic_cache_control",
    "openai_auto",
    "none",
]


@dataclass(frozen=True)
class ModelCapabilityProfile:
    model_id: str
    provider: str
    tier: ModelTier
    context_window: int
    effective_prompt_budget: int
    reasoning_protocol: ReasoningProtocol
    structured_output_mode: StructuredOutputMode
    prefix_cache_strategy: PrefixCacheStrategy
    temperature: float = 0.0
    max_thinking_tokens: int = 768
    max_repair_retries: int = 2
    supports_tool_calling: bool = True
    inferred_via: str = "metadata_heuristic"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "tier": self.tier,
            "context_window": self.context_window,
            "effective_prompt_budget": self.effective_prompt_budget,
            "reasoning_protocol": self.reasoning_protocol,
            "structured_output_mode": self.structured_output_mode,
            "prefix_cache_strategy": self.prefix_cache_strategy,
            "temperature": self.temperature,
            "max_thinking_tokens": self.max_thinking_tokens,
            "max_repair_retries": self.max_repair_retries,
            "supports_tool_calling": self.supports_tool_calling,
            "inferred_via": self.inferred_via,
            "notes": self.notes,
        }


# Optional 1-time capability probe callback:
# probe_fn(model_id, provider) -> {"supports_guided_json": bool, "supports_think_tags": bool, "context_window": int}
CapabilityProbeFn = Callable[[str, str], dict[str, Any]]


class ModelProfileResolver:
    """Dynamically infers optimal runtime parameters for any local or cloud LLM."""

    # Hard architectural cap: never dump raw full schemas even into 1M+ windows.
    HARD_MAX_PROMPT_BUDGET = 6_000
    HARD_MIN_PROMPT_BUDGET = 1_500

    def __init__(self, cache: Optional[dict[str, ModelCapabilityProfile]] = None) -> None:
        self._cache: dict[str, ModelCapabilityProfile] = cache if cache is not None else {}

    def resolve(
        self,
        model_id: str,
        provider: str = "vllm",
        provider_metadata: Optional[dict[str, Any]] = None,
        probe_fn: Optional[CapabilityProbeFn] = None,
    ) -> ModelCapabilityProfile:
        cache_key = f"{provider.lower()}::{model_id.lower()}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        meta = provider_metadata or {}
        m_low = model_id.strip().lower()
        p_low = provider.strip().lower()

        reported_ctx = int(
            meta.get("max_model_len")
            or meta.get("context_window")
            or meta.get("max_position_embeddings")
            or 0
        )

        # 1. Baseline Compact MoE Floor: Gemma 4 (26B-A4B, 31B, etc.)
        if "gemma-4" in m_low or "gemma4" in m_low:
            is_moe = "26b" in m_low or "a4b" in m_low or "moe" in m_low
            ctx = reported_ctx or 256_000
            budget = 2_600 if is_moe else 3_200
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider=p_low,
                tier="compact_moe" if is_moe else "compact_dense",
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(budget, ctx),
                reasoning_protocol="gemma4_channel",
                structured_output_mode="vllm_guided_json" if p_low in ("vllm", "sglang") else "native_response_schema",
                prefix_cache_strategy="vllm_apc" if p_low in ("vllm", "sglang") else "gemini_context_cache",
                temperature=0.0,
                max_thinking_tokens=768,
                max_repair_retries=2,
                inferred_via="gemma4_profile",
                notes="Design-for-Floor baseline (~4B active MoE params).",
            )

        # 2. Gemini Family (2.5 / 3.x Flash & Pro)
        elif "gemini" in m_low:
            is_pro = "pro" in m_low
            ctx = reported_ctx or 1_048_576
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider="gemini" if p_low in ("google", "gemini", "vertex") else p_low,
                tier="frontier" if is_pro else "mid_dense",
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(5_200 if is_pro else 4_200, ctx),
                reasoning_protocol="native_thinking_api",
                structured_output_mode="native_response_schema",
                prefix_cache_strategy="gemini_context_cache",
                temperature=0.0,
                max_thinking_tokens=1_024,
                max_repair_retries=2,
                inferred_via="gemini_profile",
            )

        # 3. DeepSeek R1 / Qwen3 / QwQ (explicit <think> reasoning tags)
        elif "deepseek-r1" in m_low or "qwen3" in m_low or "qwq" in m_low:
            is_compact = any(tag in m_low for tag in ("7b", "8b", "14b", "30b-a3b", "32b"))
            ctx = reported_ctx or 131_072
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider=p_low,
                tier="compact_moe" if "a3b" in m_low else ("compact_dense" if is_compact else "frontier"),
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(2_800 if is_compact else 4_800, ctx),
                reasoning_protocol="think_tags",
                structured_output_mode="vllm_guided_json" if p_low in ("vllm", "sglang") else "fenced_json_repair",
                prefix_cache_strategy="vllm_apc" if p_low in ("vllm", "sglang") else "none",
                temperature=0.6 if "deepseek-r1" in m_low else 0.0,
                max_thinking_tokens=1_024,
                max_repair_retries=2,
                inferred_via="think_tag_profile",
            )

        # 4. OpenAI GPT / o1 / o3 / o4
        elif any(tok in m_low for tok in ("gpt-4", "gpt-5", "o1", "o3", "o4")):
            is_reasoning_series = bool(re.search(r"(^|[-/])o[134]", m_low)) or "gpt-5" in m_low
            is_mini = "mini" in m_low or "nano" in m_low
            ctx = reported_ctx or 200_000
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider="openai" if p_low in ("openai", "azure") else p_low,
                tier="mid_dense" if is_mini else "frontier",
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(4_000 if is_mini else 5_500, ctx),
                reasoning_protocol="native_thinking_api" if is_reasoning_series else "json_plan_fallback",
                structured_output_mode="native_response_schema",
                prefix_cache_strategy="openai_auto",
                temperature=1.0 if bool(re.search(r"(^|[-/])o[134]", m_low)) else 0.0,
                max_thinking_tokens=1_024,
                max_repair_retries=2,
                inferred_via="openai_profile",
            )

        # 5. Anthropic Claude 3.5 / 3.7 / 4
        elif "claude" in m_low:
            is_haiku = "haiku" in m_low
            ctx = reported_ctx or 200_000
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider="anthropic",
                tier="mid_dense" if is_haiku else "frontier",
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(3_800 if is_haiku else 5_500, ctx),
                reasoning_protocol="native_thinking_api" if ("3.7" in m_low or "4" in m_low) else "json_plan_fallback",
                structured_output_mode="tool_calling",
                prefix_cache_strategy="anthropic_cache_control",
                temperature=0.0,
                max_thinking_tokens=1_024,
                max_repair_retries=2,
                inferred_via="anthropic_profile",
            )

        # 6. Llama 3.x / Mistral / Qwen 2.5 (non-thinking dense models -> JSON plan field)
        elif any(tok in m_low for tok in ("llama", "mistral", "mixtral", "qwen2.5")):
            is_large = any(sz in m_low for sz in ("70b", "72b", "123b", "405b"))
            ctx = reported_ctx or 131_072
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider=p_low,
                tier="mid_dense" if is_large else "compact_dense",
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(4_200 if is_large else 2_400, ctx),
                reasoning_protocol="json_plan_fallback",
                structured_output_mode="vllm_guided_json" if p_low in ("vllm", "sglang") else "fenced_json_repair",
                prefix_cache_strategy="vllm_apc" if p_low in ("vllm", "sglang") else "none",
                temperature=0.0,
                max_thinking_tokens=0,
                max_repair_retries=2,
                inferred_via="dense_open_weights_profile",
            )

        # 7. Unknown / Custom Model -> Run 1-time capability probe or safe Design-for-Floor default
        else:
            probe = probe_fn(model_id, provider) if probe_fn is not None else {}
            ctx = int(probe.get("context_window") or reported_ctx or 32_768)
            supports_guided = bool(probe.get("supports_guided_json", p_low in ("vllm", "sglang")))
            supports_think = bool(probe.get("supports_think_tags", False))
            inferred_budget = int(probe.get("effective_prompt_budget") or 2_400)
            profile = ModelCapabilityProfile(
                model_id=model_id,
                provider=p_low,
                tier="compact_dense",
                context_window=ctx,
                effective_prompt_budget=self._clamp_budget(inferred_budget, ctx),
                reasoning_protocol="think_tags" if supports_think else "json_plan_fallback",
                structured_output_mode="vllm_guided_json" if supports_guided else "fenced_json_repair",
                prefix_cache_strategy="vllm_apc" if p_low in ("vllm", "sglang") else "none",
                temperature=0.0,
                max_thinking_tokens=512 if supports_think else 0,
                max_repair_retries=2,
                inferred_via="capability_probe" if probe_fn is not None else "safe_floor_default",
                notes="Unknown model safely constrained to Design-for-Floor context ceiling.",
            )

        self._cache[cache_key] = profile
        return profile

    def _clamp_budget(self, requested: int, context_window: int) -> int:
        # Never consume more than 35% of tiny windows and never exceed HARD_MAX_PROMPT_BUDGET
        window_safe = max(self.HARD_MIN_PROMPT_BUDGET, int(context_window * 0.35))
        return max(self.HARD_MIN_PROMPT_BUDGET, min(requested, window_safe, self.HARD_MAX_PROMPT_BUDGET))


# -----------------------------------------------------------------------------
# Pluggable Embedding Layer (Dimension-Safe Catalog + Provider Protocol)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class EmbeddingModelConfig:
    model_id: str
    provider: str
    dimensions: int
    supports_matryoshka: bool = False
    query_prefix: str = ""
    document_prefix: str = ""


EMBEDDING_MODEL_CATALOG: dict[str, EmbeddingModelConfig] = {
    "BAAI/bge-m3": EmbeddingModelConfig(
        model_id="BAAI/bge-m3",
        provider="tei",
        dimensions=1024,
        supports_matryoshka=False,
    ),
    "nomic-ai/nomic-embed-text-v1.5": EmbeddingModelConfig(
        model_id="nomic-ai/nomic-embed-text-v1.5",
        provider="ollama",
        dimensions=768,
        supports_matryoshka=True,
        query_prefix="search_query: ",
        document_prefix="search_document: ",
    ),
    "google/embeddinggemma-300m": EmbeddingModelConfig(
        model_id="google/embeddinggemma-300m",
        provider="vllm",
        dimensions=768,
        supports_matryoshka=True,
    ),
    "Qwen/Qwen3-Embedding-0.6B": EmbeddingModelConfig(
        model_id="Qwen/Qwen3-Embedding-0.6B",
        provider="tei",
        dimensions=1024,
        supports_matryoshka=True,
    ),
    "gemini-embedding-001": EmbeddingModelConfig(
        model_id="gemini-embedding-001",
        provider="gemini",
        dimensions=768,
        supports_matryoshka=True,
    ),
    "text-embedding-3-small": EmbeddingModelConfig(
        model_id="text-embedding-3-small",
        provider="openai",
        dimensions=1536,
        supports_matryoshka=True,
    ),
}


class EmbeddingProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def health_check(self) -> bool: ...


_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DeterministicHashEmbeddingProvider:
    """Zero-dependency feature-hashing embedding provider for hermetic CI & offline testing.

    Supports any target dimensionality (e.g., 768, 1024, 1536) and encodes both
    word unigrams and character trigrams into L2-normalized unit vectors so
    cosine similarity genuinely captures lexical & morphological overlap.
    """

    def __init__(
        self,
        model_id: str = "deterministic-hash-v1",
        dimensions: int = 128,
        simulate_outage: bool = False,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive.")
        self._model_id = model_id
        self._dimensions = dimensions
        self.simulate_outage = simulate_outage

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def health_check(self) -> bool:
        return not self.simulate_outage

    def _embed_one(self, text: str) -> list[float]:
        if self.simulate_outage:
            raise RuntimeError(f"EmbeddingProvider '{self._model_id}' is unavailable (simulated outage).")
        vec = [0.0] * self._dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    features.append((f"t:{padded[i:i+3]}", 0.5))
        for feat, weight in features:
            digest = hashlib.blake2b(
                f"{self._model_id}|{feat}".encode("utf-8"),
                digest_size=8,
            ).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
