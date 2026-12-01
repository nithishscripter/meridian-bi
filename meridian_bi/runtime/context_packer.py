"""Adaptive M-Schema Context Packer (M3.1).

Dynamically sizes prompt blocks from `ModelCapabilityProfile` (`effective_prompt_budget`,
`tier`, `prefix_cache_strategy`, `reasoning_protocol`, `structured_output_mode`)
and aligns static blocks at the top for maximum prefix-cache hit rate.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from meridian_bi.engine.dialects import DialectRegistry
from meridian_bi.engine.join_graph import ResolvedJoinPlan
from meridian_bi.engine.schema_ir import CanonicalSchemaIR, ColumnIR, TableIR
from meridian_bi.models.registry import ModelCapabilityProfile
from meridian_bi.retrieval.hybrid_index import EnumGroundMatch, HybridSearchResult
from meridian_bi.semantics.composable_mdl import CompiledSemanticArtifact
from meridian_bi.semantics.fiscal_calendar import FiscalCalendarConfig, ResolvedDateWindow


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~3.6 chars/token for SQL+schema text)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.6))


@dataclass(frozen=True)
class GoldenSQLExample:
    question: str
    sql: str
    tables: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromptBlock:
    index: int
    name: str
    content: str
    cacheable: bool
    cache_scope: str  # "global_prefix" | "tenant_prefix" | "dynamic"
    estimated_tokens: int


@dataclass(frozen=True)
class PackedPromptContext:
    model_id: str
    provider: str
    dialect: str
    effective_prompt_budget: int
    total_estimated_tokens: int
    prefix_cache_strategy: str
    global_prefix_hash: str
    tenant_prefix_hash: str
    blocks: tuple[PromptBlock, ...]
    included_tables: tuple[str, ...]
    pruned_tables: tuple[str, ...]
    pii_denied_columns: tuple[str, ...]

    def render_full_prompt(self) -> str:
        return "\n\n".join(b.content for b in self.blocks if b.content.strip())

    def render_messages(self) -> list[dict[str, Any]]:
        """Formats prefix-cache-aligned system + user messages."""
        system_blocks = [b.content for b in self.blocks if b.cacheable and b.content.strip()]
        dynamic_blocks = [b.content for b in self.blocks if not b.cacheable and b.content.strip()]
        return [
            {
                "role": "system",
                "content": "\n\n".join(system_blocks),
                "cache_control": (
                    {"type": "ephemeral"}
                    if self.prefix_cache_strategy == "anthropic_cache_control"
                    else None
                ),
            },
            {
                "role": "user",
                "content": "\n\n".join(dynamic_blocks),
            },
        ]


class AdaptiveMSchemaPacker:
    """Packs pruned M-Schema + Semantic + Join + State blocks within model token budgets."""

    def pack(
        self,
        question: str,
        profile: ModelCapabilityProfile,
        schema_ir: CanonicalSchemaIR,
        dialect: str,
        join_plan: Optional[ResolvedJoinPlan] = None,
        compiled_semantics: Optional[CompiledSemanticArtifact] = None,
        retrieval: Optional[HybridSearchResult] = None,
        fiscal_config: Optional[FiscalCalendarConfig] = None,
        fiscal_bounds: Optional[ResolvedDateWindow] = None,
        conversation_state_summary: str = "",
        golden_examples: Optional[list[GoldenSQLExample]] = None,
        pii_policies: Optional[dict[str, str]] = None,
    ) -> PackedPromptContext:
        budget = profile.effective_prompt_budget
        is_compact = profile.tier in ("compact_moe", "compact_dense") or budget <= 3600
        max_tables = 6 if is_compact else 12
        max_golden = 2 if is_compact else 4
        max_cols_per_table = 12 if is_compact else 20
        canonical_dialect = DialectRegistry.get(dialect).canonical_name

        policies = {k.lower(): v.lower() for k, v in (pii_policies or {}).items()}
        pii_denied: list[str] = []

        # Block 1: Global System Rules + Output Contract + Dialect Rules (Cacheable Global Prefix)
        b1_text = self._build_global_rules_block(canonical_dialect, profile)
        # Block 2: Tenant Fiscal Calendar + Global Policies (Cacheable Tenant Prefix)
        b2_text = self._build_tenant_policy_block(
            schema_ir.tenant_id, fiscal_config, policies
        )

        # Select priority tables from join_plan, retrieval hits, and active metrics
        selected_table_fqns, pruned_fqns = self._select_tables(
            schema_ir=schema_ir,
            join_plan=join_plan,
            compiled_semantics=compiled_semantics,
            retrieval=retrieval,
            max_tables=max_tables,
        )

        # Identify bound columns from semantics + join edges so they are never pruned
        pinned_cols = self._collect_pinned_columns(join_plan, compiled_semantics)

        # Block 4: Join Paths + Chasm Warnings
        b4_text = join_plan.render_m_schema_join_block() if join_plan and join_plan.edges else ""

        # Block 5: Composed Metrics, Segments, Grounded Enums & Fiscal Bounds
        b5_text = self._build_semantics_and_grounding_block(
            compiled_semantics=compiled_semantics,
            retrieval=retrieval,
            fiscal_bounds=fiscal_bounds,
        )

        # Block 6: Compact Conversation State (Follow-ups only)
        b6_text = (
            f"[CONVERSATION STATE]\n{conversation_state_summary.strip()}"
            if conversation_state_summary.strip()
            else ""
        )

        # Block 7: Golden SQL Examples (capped dynamically)
        examples = (golden_examples or [])[:max_golden]
        b7_text = self._build_golden_block(examples)

        # Compute remaining budget for Block 3 (M-Schema) + Question
        question_block = f"[USER QUESTION]\n{question.strip()}"
        fixed_tokens = (
            estimate_tokens(b1_text)
            + estimate_tokens(b2_text)
            + estimate_tokens(b4_text)
            + estimate_tokens(b5_text)
            + estimate_tokens(b6_text)
            + estimate_tokens(question_block)
        )
        # Reserve space for M-Schema; trim golden examples / state if needed
        if fixed_tokens + estimate_tokens(b7_text) > int(budget * 0.75) and b7_text:
            examples = examples[:1] if is_compact else examples[:2]
            b7_text = self._build_golden_block(examples)

        remaining_for_schema = max(250, budget - fixed_tokens - estimate_tokens(b7_text) - 40)

        b3_text, final_included, extra_pruned, pii_denied = self._build_m_schema_block(
            schema_ir=schema_ir,
            table_fqns=selected_table_fqns,
            pinned_cols=pinned_cols,
            policies=policies,
            max_cols_per_table=max_cols_per_table,
            token_budget=remaining_for_schema,
        )
        all_pruned = tuple(sorted(set(pruned_fqns) | set(extra_pruned)))

        # Final safety trim if still slightly over budget
        raw_blocks = [
            (1, "global_rules", b1_text, True, "global_prefix"),
            (2, "tenant_policies", b2_text, True, "tenant_prefix"),
            (3, "m_schema", b3_text, False, "dynamic"),
            (4, "join_paths", b4_text, False, "dynamic"),
            (5, "semantics_and_grounding", b5_text, False, "dynamic"),
            (6, "conversation_state", b6_text, False, "dynamic"),
            (7, "golden_sql", b7_text, False, "dynamic"),
            (8, "user_question", question_block, False, "dynamic"),
        ]

        # Enforce strict ceiling <= profile.effective_prompt_budget
        def _total(blocks_list: list[tuple[int, str, str, bool, str]]) -> int:
            return sum(estimate_tokens(c) for _, _, c, _, _ in blocks_list if c.strip())

        if _total(raw_blocks) > budget:
            # Drop golden SQL first if over budget
            raw_blocks = [
                (i, n, "" if n == "golden_sql" else c, ca, sc)
                for i, n, c, ca, sc in raw_blocks
            ]
        if _total(raw_blocks) > budget:
            # Trim M-Schema lines from the bottom until within budget
            excess = _total(raw_blocks) - budget
            m_lines = b3_text.splitlines()
            while excess > 0 and len(m_lines) > 3:
                removed = m_lines.pop()
                excess -= estimate_tokens(removed)
            b3_trimmed = "\n".join(m_lines)
            raw_blocks = [
                (i, n, b3_trimmed if n == "m_schema" else c, ca, sc)
                for i, n, c, ca, sc in raw_blocks
            ]

        blocks = tuple(
            PromptBlock(
                index=idx,
                name=name,
                content=content,
                cacheable=cacheable,
                cache_scope=scope,
                estimated_tokens=estimate_tokens(content),
            )
            for idx, name, content, cacheable, scope in raw_blocks
            if content.strip()
        )
        total_tokens = sum(b.estimated_tokens for b in blocks)
        global_hash = hashlib.sha256(b1_text.encode("utf-8")).hexdigest()[:16]
        tenant_hash = hashlib.sha256(b2_text.encode("utf-8")).hexdigest()[:16]

        return PackedPromptContext(
            model_id=profile.model_id,
            provider=profile.provider,
            dialect=canonical_dialect,
            effective_prompt_budget=budget,
            total_estimated_tokens=total_tokens,
            prefix_cache_strategy=profile.prefix_cache_strategy,
            global_prefix_hash=global_hash,
            tenant_prefix_hash=tenant_hash,
            blocks=blocks,
            included_tables=tuple(final_included),
            pruned_tables=all_pruned,
            pii_denied_columns=tuple(sorted(set(pii_denied))),
        )

    def _build_global_rules_block(
        self, dialect: str, profile: ModelCapabilityProfile
    ) -> str:
        output_hint = (
            'Return JSON: {"sql": "...", "tables_used": [...], "notes": "..."}'
            if profile.structured_output_mode != "fenced_json_repair"
            else 'Return a single ```json block: {"plan": "...", "sql": "...", "tables_used": [...]}'
        )
        return (
            "[SYSTEM RULES & DIALECT CONTRACT]\n"
            f"- Target SQL Dialect: {dialect}. Generate a single read-only SELECT/WITH query.\n"
            "- Use ONLY the tables, columns, and verified JOIN paths provided below.\n"
            "- Never invent table names, columns, or enum literals.\n"
            "- Respect Fan-Out/Chasm guards; pre-aggregate fact tables in CTEs if warned.\n"
            f"- {output_hint}"
        )

    def _build_tenant_policy_block(
        self,
        tenant_id: str,
        fiscal_config: Optional[FiscalCalendarConfig],
        policies: dict[str, str],
    ) -> str:
        lines = [f"[TENANT POLICIES — {tenant_id}]"]
        if fiscal_config is not None:
            lines.append(
                f"- Calendar: tz={fiscal_config.timezone}, "
                f"fiscal_year_start_month={fiscal_config.fiscal_year_start_month}, "
                f"week_start={fiscal_config.week_start_day}"
            )
        else:
            lines.append("- Calendar: tz=UTC, fiscal_year_start_month=1, week_start=monday")
        if policies:
            masked = [c for c, act in sorted(policies.items()) if act == "mask"]
            denied = [c for c, act in sorted(policies.items()) if act == "deny"]
            if denied:
                lines.append(f"- PII Denied Columns: {len(denied)} column(s) stripped from schema")
            if masked:
                lines.append(f"- PII Masked Columns (auto-redacted): {', '.join(masked[:8])}")
        return "\n".join(lines)

    def _select_tables(
        self,
        schema_ir: CanonicalSchemaIR,
        join_plan: Optional[ResolvedJoinPlan],
        compiled_semantics: Optional[CompiledSemanticArtifact],
        retrieval: Optional[HybridSearchResult],
        max_tables: int,
    ) -> tuple[list[str], list[str]]:
        ordered: list[str] = []
        seen: set[str] = set()

        def _add(fqn: str) -> None:
            if fqn and fqn not in seen and schema_ir.get_table(fqn) is not None:
                seen.add(fqn)
                ordered.append(fqn)

        if join_plan:
            for t in join_plan.all_tables:
                _add(t)

        if retrieval:
            for hit in retrieval.hits:
                for t in hit.card.tables:
                    _add(t)

        if compiled_semantics:
            for m in compiled_semantics.active_metrics().values():
                for t in m.required_tables:
                    _add(t)

        for t in schema_ir.tables:
            if len(ordered) >= max_tables:
                break
            _add(t.fqn)

        included = ordered[:max_tables]
        included_set = set(included)
        pruned = [t.fqn for t in schema_ir.tables if t.fqn not in included_set]
        return included, pruned

    def _collect_pinned_columns(
        self,
        join_plan: Optional[ResolvedJoinPlan],
        compiled_semantics: Optional[CompiledSemanticArtifact],
    ) -> set[str]:
        pinned: set[str] = set()
        if join_plan:
            for edge in join_plan.edges:
                for src_c, dst_c in edge.join_pairs:
                    pinned.add(f"{edge.src_table}.{src_c}".lower())
                    pinned.add(f"{edge.dst_table}.{dst_c}".lower())
        if compiled_semantics:
            for m in compiled_semantics.active_metrics().values():
                for c in m.column_refs:
                    pinned.add(c.lower())
            for d in compiled_semantics.active_dimensions().values():
                pinned.add(d.column_ref.lower())
        return pinned

    def _build_m_schema_block(
        self,
        schema_ir: CanonicalSchemaIR,
        table_fqns: list[str],
        pinned_cols: set[str],
        policies: dict[str, str],
        max_cols_per_table: int,
        token_budget: int,
    ) -> tuple[str, list[str], list[str], list[str]]:
        lines = ["[M-SCHEMA]"]
        used_tokens = estimate_tokens(lines[0])
        included: list[str] = []
        pruned: list[str] = []
        denied_cols: list[str] = []

        for fqn in table_fqns:
            table = schema_ir.get_table(fqn)
            if table is None:
                continue
            table_lines, tbl_denied = self._format_table_m_schema(
                table, pinned_cols, policies, max_cols_per_table
            )
            denied_cols.extend(tbl_denied)
            block_str = "\n".join(table_lines)
            blk_tokens = estimate_tokens(block_str)
            if used_tokens + blk_tokens > token_budget and included:
                pruned.append(fqn)
                continue
            lines.extend(table_lines)
            used_tokens += blk_tokens
            included.append(fqn)

        return "\n".join(lines), included, pruned, denied_cols

    def _format_table_m_schema(
        self,
        table: TableIR,
        pinned_cols: set[str],
        policies: dict[str, str],
        max_cols: int,
    ) -> tuple[list[str], list[str]]:
        pk_set = set(table.inferred_pk_columns) | {
            c.name for c in table.columns if c.is_explicit_pk
        }
        denied: list[str] = []

        def _col_priority(col: ColumnIR) -> tuple[int, str]:
            full = f"{table.fqn}.{col.name}".lower()
            short = f"{table.short_name}.{col.name}".lower()
            if col.name in pk_set or col.is_explicit_pk:
                return (0, col.name)
            if full in pinned_cols or short in pinned_cols:
                return (1, col.name)
            tf_val = col.type_family.value if hasattr(col.type_family, "value") else str(col.type_family)
            if tf_val in ("DATE", "TIMESTAMP", "DECIMAL", "FLOAT", "INT"):
                return (2, col.name)
            return (3, col.name)

        sorted_cols = sorted(table.columns, key=_col_priority)
        col_lines: list[str] = []
        for col in sorted_cols:
            full_key = f"{table.fqn}.{col.name}".lower()
            short_key = f"{table.short_name}.{col.name}".lower()
            policy = policies.get(full_key) or policies.get(short_key)
            if policy == "deny":
                denied.append(f"{table.fqn}.{col.name}")
                continue
            if len(col_lines) >= max_cols:
                break
            tf_val = col.type_family.value if hasattr(col.type_family, "value") else str(col.type_family)
            tags: list[str] = [tf_val]
            if col.name in pk_set or col.is_explicit_pk:
                tags.append("PK")
            if policy == "mask":
                tags.append("PII:MASK")
            top_vals: list[str] = list(col.check_enum_values)
            if not top_vals and col.stats is not None:
                if col.stats.enum_values:
                    top_vals = [ev.val for ev in col.stats.enum_values[:4]]
                elif col.stats.sample_values:
                    top_vals = [str(v) for v in col.stats.sample_values[:4]]
            if top_vals:
                vals = ", ".join(repr(v) for v in top_vals[:4])
                tags.append(f"vals=[{vals}]")
            col_lines.append(f"  - {col.name} ({', '.join(tags)})")

        header = f"Table {table.fqn} [role={table.role_hint}, ~rows={table.est_rows}]"
        return [header, *col_lines], denied

    def _build_semantics_and_grounding_block(
        self,
        compiled_semantics: Optional[CompiledSemanticArtifact],
        retrieval: Optional[HybridSearchResult],
        fiscal_bounds: Optional[ResolvedDateWindow],
    ) -> str:
        lines: list[str] = []
        if compiled_semantics:
            active_m = list(compiled_semantics.active_metrics().values())[:6]
            if active_m:
                lines.append("[COMPOSED METRICS]")
                for m in active_m:
                    flt = f" WHERE {' AND '.join(m.required_filters_sql)}" if m.required_filters_sql else ""
                    lines.append(f"- {m.metric_id} ({m.name}): {m.expanded_formula_sql}{flt}")
            active_d = list(compiled_semantics.active_dimensions().values())[:6]
            if active_d:
                lines.append("[JOIN-PINNED DIMENSIONS]")
                for d in active_d:
                    pins = f" [pins: {', '.join(d.join_pins)}]" if d.join_pins else ""
                    lines.append(f"- {d.dimension_id} ({d.name}): {d.sql_expr}{pins}")
        if retrieval and retrieval.enum_matches:
            lines.append("[GROUNDED LITERAL VALUES]")
            for em in retrieval.enum_matches[:6]:
                lines.append(
                    f"- {em.table_fqn}.{em.column_name} = '{em.matched_value}' (sim={em.trigram_similarity:.2f})"
                )
        if fiscal_bounds:
            lines.append("[FISCAL CALENDAR BOUNDS]")
            lines.append(
                f"- {fiscal_bounds.label}: {fiscal_bounds.sql_predicate} (trunc={fiscal_bounds.date_trunc_expr})"
            )
        return "\n".join(lines)

    def _build_golden_block(self, examples: list[GoldenSQLExample]) -> str:
        if not examples:
            return ""
        lines = ["[VERIFIED GOLDEN SQL EXAMPLES]"]
        for ex in examples:
            lines.append(f"Q: {ex.question}\nSQL: {ex.sql}")
        return "\n".join(lines)
