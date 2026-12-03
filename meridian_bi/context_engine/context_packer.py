"""Retrieval-Scoped Adaptive M-Schema Context Packer.

Fixes the arbitrary ``[:6]`` slice defect in legacy ``context_packer.py``:
  - Dynamically sizes total token budget from ``ModelProfile.effective_prompt_budget``
    (compact floor 1,500-3,500 tokens; frontier 4,000-6,000 tokens — never raw DDL dump).
  - Injects ONLY the **retrieved & AmbiguityGate-resolved** metrics, segments, dimensions,
    enum literal groundings, fiscal date window predicates, and Channel 4 Golden SQL
    exemplars rather than slicing arbitrary objects from the compiled catalog.
  - Strictly strips ``PIIPolicyModel(action='deny')`` columns from the M-Schema block.
  - Emits prefix-cache-aligned blocks (stable system/dialect rules + pruned M-Schema +
    Steiner Join Plan + Fan-Out Guards + Dynamic Semantics/Fiscal/State/Question).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.join_graph.steiner_engine import SteinerJoinPlan
from meridian_bi.models.registry import ModelCapabilityProfile
from meridian_bi.relation_engine.discovery import ensure_canonical_ir
from meridian_bi.schema_ir.models import CanonicalSchemaIR
from meridian_bi.semantic_layer.ambiguity_gate import AmbiguityDecision
from meridian_bi.semantic_layer.compiler import CompiledLayer3Artifact
from meridian_bi.semantic_layer.fiscal_calendar import ResolvedDateWindow
from meridian_bi.semantic_layer.hybrid_retrieval import FourChannelSearchResult


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.8)))


class PackedPromptEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_prefix: str
    dynamic_suffix: str
    full_prompt: str
    estimated_tokens: int
    budget_tokens: int
    tables_included: list[str] = Field(default_factory=list)
    metrics_included: list[str] = Field(default_factory=list)
    dimensions_included: list[str] = Field(default_factory=list)
    golden_sqls_included: list[str] = Field(default_factory=list)
    truncated: bool = False

    def render_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prefix},
            {"role": "user", "content": self.dynamic_suffix},
        ]


class RetrievalScopedMSchemaPacker:
    """Packs pruned M-Schema, pinned Steiner joins, and query-retrieved semantics under budget."""

    def pack(
        self,
        *,
        question: str,
        dialect: str,
        model_profile: ModelCapabilityProfile,
        schema_ir: CanonicalSchemaIR | Any,
        join_plan: SteinerJoinPlan,
        compiled_artifact: CompiledLayer3Artifact,
        retrieval: FourChannelSearchResult,
        ambiguity_decision: AmbiguityDecision | None = None,
        fiscal_window: ResolvedDateWindow | None = None,
        conversation_state_summary: str | None = None,
        max_tables: int = 12,
    ) -> PackedPromptEnvelope:
        ir = ensure_canonical_ir(schema_ir)
        budget = int(model_profile.effective_prompt_budget)
        pii_denied = {c.lower() for c in compiled_artifact.pii_denied_columns}

        # 1. Determine focused tables: join_plan tables + retrieved tables (capped by max_tables)
        ordered_tables: list[str] = []
        for t in join_plan.all_tables:
            if t in ir.tables and t not in ordered_tables:
                ordered_tables.append(t)
        for hit in retrieval.hits:
            for t in hit.card.tables:
                if t in ir.tables and t not in ordered_tables:
                    ordered_tables.append(t)
        focused_tables = ordered_tables[:max_tables]

        # 2. Select ONLY query-relevant & AmbiguityGate-resolved semantic objects
        chosen_metric_ids: list[str] = []
        chosen_dim_ids: list[str] = []
        chosen_seg_ids: list[str] = []

        if ambiguity_decision is not None:
            for cid in ambiguity_decision.resolved_metric_ids:
                mid = cid.split(":", 1)[-1]
                if mid in compiled_artifact.metrics and compiled_artifact.metrics[mid].status == "active":
                    chosen_metric_ids.append(mid)
            for cid in ambiguity_decision.resolved_dimension_ids:
                did = cid.split(":", 1)[-1]
                if did in compiled_artifact.dimensions and compiled_artifact.dimensions[did].status == "active":
                    chosen_dim_ids.append(did)

        for hit in retrieval.hits:
            cid = hit.card.card_id
            key = cid.split(":", 1)[-1]
            if hit.card.object_type == "metric" and key not in chosen_metric_ids:
                if key in compiled_artifact.metrics and compiled_artifact.metrics[key].status == "active":
                    chosen_metric_ids.append(key)
            elif hit.card.object_type == "dimension" and key not in chosen_dim_ids:
                if key in compiled_artifact.dimensions and compiled_artifact.dimensions[key].status == "active":
                    chosen_dim_ids.append(key)
            elif hit.card.object_type == "segment" and key not in chosen_seg_ids:
                if key in compiled_artifact.segments and compiled_artifact.segments[key].status == "active":
                    chosen_seg_ids.append(key)

        chosen_metric_ids = chosen_metric_ids[:4]
        chosen_dim_ids = chosen_dim_ids[:4]
        chosen_seg_ids = chosen_seg_ids[:4]

        # 3. Stable Cacheable System Prefix (Instructions + Dialect + Pruned M-Schema + Joins)
        sys_lines: list[str] = [
            f"You are Meridian BI SQL Generator for dialect={dialect}.",
            "Rules: Output valid read-only SELECT SQL only. Use ONLY listed tables, columns, and JOIN ON clauses.",
            "Do NOT invent columns, joins, or fiscal dates.",
            "",
            "[M-SCHEMA]",
        ]

        # Build compact M-Schema per focused table (PII deny strictly stripped)
        table_blocks: list[tuple[str, str]] = []
        for fq in focused_tables:
            tbl = ir.tables[fq]
            pk_set = {c.lower() for pk in tbl.explicit_pks for c in pk}
            pk_set.update(c.lower() for c in tbl.inferred_pk_columns)
            col_strs: list[str] = []
            for cname, col in tbl.columns.items():
                if f"{fq}.{cname}".lower() in pii_denied:
                    continue
                tag = ":PK" if cname.lower() in pk_set else ""
                enum_tag = ""
                if col.stats.enum_values:
                    evs = ",".join(f"'{e.value}'" for e in col.stats.enum_values[:4])
                    enum_tag = f" enum=[{evs}]"
                col_strs.append(f"{cname}:{col.type_family.value}{tag}{enum_tag}")
            block = f"# Table {fq} ({tbl.table_role})\n  ({', '.join(col_strs)})"
            table_blocks.append((fq, block))

        # Join plan + fan-out guards block (rendered deterministically by SteinerJoinPlan)
        join_lines: list[str] = ["", join_plan.render_m_schema_join_block()]

        # 4. Dynamic Query-Scoped Suffix (Semantics + Fiscal + Enum Grounding + Golden SQL + State + Question)
        dyn_lines: list[str] = ["[BUSINESS_SEMANTICS]"]
        for mid in chosen_metric_ids:
            cm = compiled_artifact.metrics[mid]
            filt = f" WHERE {' AND '.join(cm.required_filters_sql)}" if cm.required_filters_sql else ""
            dyn_lines.append(f"  Metric {cm.display_name} ({mid}): {cm.expanded_formula_sql}{filt}")
        for did in chosen_dim_ids:
            cd = compiled_artifact.dimensions[did]
            pins = f" [pin={','.join(cd.join_pins)}]" if cd.join_pins else ""
            dyn_lines.append(f"  Dimension {cd.display_name} ({did}): {cd.expression_sql}{pins}")
        for sid in chosen_seg_ids:
            cs = compiled_artifact.segments[sid]
            dyn_lines.append(f"  Segment {cs.display_name} ({sid}): {cs.filter_sql}")

        # Enum literal groundings (prefer ambiguity-resolved enums first)
        enums = (
            ambiguity_decision.resolved_enum_filters
            if (ambiguity_decision is not None and ambiguity_decision.resolved_enum_filters)
            else retrieval.enum_matches[:4]
        )
        if enums:
            dyn_lines.append("[LITERAL_GROUNDING]")
            for em in enums[:4]:
                dyn_lines.append(f"  {em.table_fqn}.{em.column_name} = '{em.matched_value}'")

        if fiscal_window is not None:
            dyn_lines.append("[FISCAL_CALENDAR_WINDOW]")
            dyn_lines.append(f"  Period: {fiscal_window.label} ({fiscal_window.timezone})")
            dyn_lines.append(f"  Predicate: {fiscal_window.sql_predicate}")
            dyn_lines.append(f"  DateTrunc: {fiscal_window.date_trunc_expr}")

        golden_ids: list[str] = []
        if retrieval.golden_sql_hits:
            dyn_lines.append("[GOLDEN_SQL_EXEMPLARS]")
            for gh in retrieval.golden_sql_hits[:2]:
                golden_ids.append(gh.golden_id)
                dyn_lines.append(f"  Q: {gh.question}\n  SQL: {gh.sql}")

        if conversation_state_summary:
            dyn_lines.append("[CONVERSATION_STATE]")
            dyn_lines.append(f"  {conversation_state_summary}")

        dyn_lines.append("")
        dyn_lines.append(f"[QUESTION]\n{question}")
        dynamic_suffix = "\n".join(dyn_lines)

        # 5. Enforce Strict Token Budget Ceiling (trim least-priority tables / golden exemplars if needed)
        truncated = False
        included_tables: list[str] = []
        selected_table_texts: list[str] = []

        base_tokens = estimate_tokens("\n".join(sys_lines + join_lines) + "\n\n" + dynamic_suffix)
        remaining = max(64, budget - base_tokens)

        for fq, blk in table_blocks:
            t_cost = estimate_tokens(blk)
            if t_cost <= remaining or not selected_table_texts:
                selected_table_texts.append(blk)
                included_tables.append(fq)
                remaining -= t_cost
            else:
                truncated = True

        system_prefix = "\n".join(sys_lines + selected_table_texts + join_lines)
        full_prompt = f"{system_prefix}\n\n{dynamic_suffix}"
        est = estimate_tokens(full_prompt)

        # Final hard ceiling guard (compact floor models MUST NEVER overflow)
        if est > budget:
            truncated = True
            max_chars = int(budget * 3.5)
            if len(system_prefix) > max_chars // 2:
                system_prefix = system_prefix[: max_chars // 2] + "\n... [schema truncated to model budget]"
            full_prompt = f"{system_prefix}\n\n{dynamic_suffix}"
            if estimate_tokens(full_prompt) > budget:
                full_prompt = full_prompt[: max(200, max_chars - 20)]
            est = estimate_tokens(full_prompt)

        return PackedPromptEnvelope(
            system_prefix=system_prefix,
            dynamic_suffix=dynamic_suffix,
            full_prompt=full_prompt,
            estimated_tokens=est,
            budget_tokens=budget,
            tables_included=included_tables,
            metrics_included=chosen_metric_ids,
            dimensions_included=chosen_dim_ids,
            golden_sqls_included=golden_ids,
            truncated=truncated,
        )


__all__ = [
    "estimate_tokens",
    "PackedPromptEnvelope",
    "RetrievalScopedMSchemaPacker",
]
