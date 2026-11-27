"""Milestone 0 Integration & Security Tests:
  - PostgreSQL 16 RLS Migration Audit (ENABLE + FORCE RLS on every tenant table)
  - Envelope Encryption Credential Vault (round-trip, tamper rejection, AAD tenant binding, log redaction)
  - TenantScopedCache strict `t:{tenant_id}:{ns}:{key}` isolation
  - ModelProfileResolver dynamic inference across 7+ LLM families & unknown model probe
  - MeridianServiceController multi-tenant ingestion isolation
"""

from __future__ import annotations

import base64
import pathlib
import re
import time
import unittest
import uuid

from meridian_bi.api import MeridianServiceController, create_app
from meridian_bi.models import (
    EMBEDDING_MODEL_CATALOG,
    DeterministicHashEmbeddingProvider,
    ModelProfileResolver,
)
from meridian_bi.security import (
    CredentialVault,
    EnvelopeCiphertext,
    LocalDevEnvelopeKMS,
    RedactedSecret,
    TenantContext,
    TenantIsolationError,
    TenantScopedCache,
    VaultSecurityError,
    build_rls_session_sql,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class TestMilestone0SecurityAndModels(unittest.TestCase):
    def test_postgres_rls_migration_enforces_enable_and_force_rls_on_all_tenant_tables(self) -> None:
        sql = (REPO_ROOT / "migrations" / "001_init_rls.sql").read_text(encoding="utf-8")
        # Extensions required by architecture
        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector;", sql)
        self.assertIn("CREATE EXTENSION IF NOT EXISTS pg_trgm;", sql)

        tenant_tables = (
            "tenant_connections",
            "schema_ir_snapshots",
            "relationship_edges",
            "semantic_objects",
            "semantic_embeddings",
            "enum_value_index",
        )
        for tbl in tenant_tables:
            self.assertIn(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;", sql)
            self.assertIn(f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;", sql)
            self.assertRegex(
                sql,
                rf"CREATE POLICY\s+\w+\s+ON\s+{tbl}\s+USING\s*\(tenant_id\s*=\s*current_setting\('app\.current_tenant_id',\s*true\)::uuid\)",
            )

        # Verify dimension-safe halfvec column (no hardcoded vector(768))
        self.assertIn("embedding_vec halfvec,", sql)
        self.assertNotRegex(sql, r"vector\(\d+\)")

    def test_envelope_encryption_vault_roundtrip_tamper_and_cross_tenant_aad_rejection(self) -> None:
        vault = CredentialVault(LocalDevEnvelopeKMS())
        tenant_a = str(uuid.uuid4())
        tenant_b = str(uuid.uuid4())

        dsns = [
            ("postgres", "postgresql://bi_reader:s3cr3t@db.acme.internal:5432/analytics"),
            ("mysql", "mysql+pymysql://bi_ro:pass123@mysql.acme.internal:3306/erp"),
            ("mariadb", "mariadb+pymysql://bi_ro:pass123@maria.acme.internal:3306/erp"),
            ("oracle", "oracle+oracledb://bi_ro:pass123@ora.acme.internal:1521/ORCL"),
            ("mssql", "mssql+pyodbc://bi_ro:pass123@sql.acme.internal:1433/Retail"),
        ]
        for dialect, dsn in dsns:
            env = vault.encrypt_dsn(tenant_a, dsn, dialect=dialect, strict_read_only_user=True)
            secret = vault.decrypt_dsn(tenant_a, dialect=dialect, envelope=env)
            self.assertIsInstance(secret, RedactedSecret)
            self.assertEqual(secret.reveal(), dsn)
            # Plaintext credential must NEVER leak in str() or repr()
            self.assertNotIn("s3cr3t", str(secret))
            self.assertNotIn("s3cr3t", repr(secret))
            self.assertNotIn("pass123", str(secret))

        # 1. Cross-tenant ciphertext transplant attack must fail
        env_a = vault.encrypt_dsn(tenant_a, dsns[0][1], dialect="postgres")
        with self.assertRaises(VaultSecurityError):
            vault.decrypt_dsn(tenant_b, dialect="postgres", envelope=env_a)

        # Even if attacker forges `aad_tenant_id` field to tenant_b, cryptographic AAD verification MUST fail
        forged_env = EnvelopeCiphertext(
            ciphertext_b64=env_a.ciphertext_b64,
            wrapped_dek_b64=env_a.wrapped_dek_b64,
            nonce_b64=env_a.nonce_b64,
            tag_b64=env_a.tag_b64,
            aad_tenant_id=tenant_b,
            kms_key_id=env_a.kms_key_id,
            algorithm=env_a.algorithm,
            key_version=env_a.key_version,
        )
        with self.assertRaises(VaultSecurityError):
            vault.decrypt_dsn(tenant_b, dialect="postgres", envelope=forged_env)

        # 2. Ciphertext bit-flip tampering must fail authentication
        raw_ct = bytearray(base64.b64decode(env_a.ciphertext_b64))
        raw_ct[0] ^= 0xFF
        tampered = EnvelopeCiphertext(
            ciphertext_b64=base64.b64encode(bytes(raw_ct)).decode("ascii"),
            wrapped_dek_b64=env_a.wrapped_dek_b64,
            nonce_b64=env_a.nonce_b64,
            tag_b64=env_a.tag_b64,
            aad_tenant_id=env_a.aad_tenant_id,
            kms_key_id=env_a.kms_key_id,
            algorithm=env_a.algorithm,
            key_version=env_a.key_version,
        )
        with self.assertRaises(VaultSecurityError):
            vault.decrypt_dsn(tenant_a, dialect="postgres", envelope=tampered)

        # 3. Strict read-only guard rejects privileged root/sa/postgres users and mismatched dialect schemes
        with self.assertRaises(VaultSecurityError):
            vault.encrypt_dsn(tenant_a, "mysql://root:pw@host:3306/db", dialect="mysql", strict_read_only_user=True)
        with self.assertRaises(VaultSecurityError):
            vault.encrypt_dsn(tenant_a, "postgresql://bi_ro:pw@host:5432/db", dialect="oracle")

    def test_tenant_scoped_cache_and_rls_session_isolation(self) -> None:
        tid_a = str(uuid.uuid4())
        tid_b = str(uuid.uuid4())
        ctx_a = TenantContext(tenant_id=tid_a)
        ctx_b = TenantContext(tenant_id=tid_b)

        # Reject SQL-injection attempts in tenant_id
        with self.assertRaises(TenantIsolationError):
            build_rls_session_sql("'; DROP TABLE tenants; --")
        self.assertEqual(ctx_a.rls_sql, f"SET LOCAL app.current_tenant_id = '{tid_a}';")

        cache = TenantScopedCache()
        key_a = cache.set(ctx_a, "join_graph", "latest", {"secret_table": "acme_payroll"})
        key_b = cache.set(ctx_b, "join_graph", "latest", {"secret_table": "globex_sales"})

        self.assertTrue(key_a.startswith(f"t:{tid_a}:join_graph:"))
        self.assertTrue(key_b.startswith(f"t:{tid_b}:join_graph:"))
        self.assertEqual(cache.get(ctx_a, "join_graph", "latest"), {"secret_table": "acme_payroll"})
        self.assertEqual(cache.get(ctx_b, "join_graph", "latest"), {"secret_table": "globex_sales"})

        # Cross-tenant raw read MUST raise TenantIsolationError
        with self.assertRaises(TenantIsolationError):
            cache.get_raw_guarded(ctx_b, key_a)

        # TTL expiration works
        cache.set(ctx_a, "session", "s1", {"turn": 1}, ttl_seconds=0.01)
        time.sleep(0.02)
        self.assertIsNone(cache.get(ctx_a, "session", "s1"))

        # Namespace invalidation only clears Tenant A
        removed = cache.invalidate_namespace(ctx_a, "join_graph")
        self.assertEqual(removed, 1)
        self.assertIsNone(cache.get(ctx_a, "join_graph", "latest"))
        self.assertIsNotNone(cache.get(ctx_b, "join_graph", "latest"))

    def test_model_profile_resolver_dynamic_inference_across_model_families(self) -> None:
        resolver = ModelProfileResolver()

        gemma = resolver.resolve("google/gemma-4-26B-A4B-it", provider="vllm")
        self.assertEqual(gemma.tier, "compact_moe")
        self.assertEqual(gemma.reasoning_protocol, "gemma4_channel")
        self.assertEqual(gemma.structured_output_mode, "vllm_guided_json")
        self.assertEqual(gemma.prefix_cache_strategy, "vllm_apc")
        self.assertLessEqual(gemma.effective_prompt_budget, 3_500)

        gemini = resolver.resolve("gemini-2.5-pro", provider="gemini", provider_metadata={"context_window": 1_048_576})
        self.assertEqual(gemini.tier, "frontier")
        self.assertEqual(gemini.reasoning_protocol, "native_thinking_api")
        # Even with 1M context window, prompt budget MUST stay <= 6000 tokens
        self.assertLessEqual(gemini.effective_prompt_budget, 6_000)

        qwen3 = resolver.resolve("Qwen/Qwen3-30B-A3B", provider="vllm")
        self.assertEqual(qwen3.reasoning_protocol, "think_tags")
        self.assertEqual(qwen3.tier, "compact_moe")

        deepseek = resolver.resolve("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", provider="vllm")
        self.assertEqual(deepseek.reasoning_protocol, "think_tags")
        self.assertEqual(deepseek.temperature, 0.6)

        claude = resolver.resolve("claude-3.7-sonnet", provider="anthropic")
        self.assertEqual(claude.structured_output_mode, "tool_calling")
        self.assertEqual(claude.prefix_cache_strategy, "anthropic_cache_control")

        o3 = resolver.resolve("o3-mini", provider="openai")
        self.assertEqual(o3.reasoning_protocol, "native_thinking_api")
        self.assertEqual(o3.temperature, 1.0)

        llama = resolver.resolve("meta-llama/Llama-3.3-70B-Instruct", provider="vllm")
        self.assertEqual(llama.reasoning_protocol, "json_plan_fallback")

        # Unknown custom model triggers 1-time capability probe
        probe_calls = []

        def fake_probe(mid: str, prov: str) -> dict[str, object]:
            probe_calls.append((mid, prov))
            return {"supports_guided_json": True, "supports_think_tags": True, "context_window": 65_536}

        custom = resolver.resolve("acme/fin-sql-12b-v2", provider="vllm", probe_fn=fake_probe)
        self.assertEqual(custom.inferred_via, "capability_probe")
        self.assertEqual(custom.reasoning_protocol, "think_tags")
        self.assertEqual(custom.structured_output_mode, "vllm_guided_json")
        self.assertLessEqual(custom.effective_prompt_budget, 3_500)
        # Second call served from cache without re-probing
        resolver.resolve("acme/fin-sql-12b-v2", provider="vllm", probe_fn=fake_probe)
        self.assertEqual(len(probe_calls), 1)

        # Verify embedding catalog & deterministic provider
        self.assertIn("BAAI/bge-m3", EMBEDDING_MODEL_CATALOG)
        self.assertIn("gemini-embedding-001", EMBEDDING_MODEL_CATALOG)
        emb = DeterministicHashEmbeddingProvider(model_id="test-emb", dimensions=256)
        vecs = emb.embed_documents(["net revenue", "gross margin"])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), 256)

    def test_service_controller_tenant_isolation_and_app_factory(self) -> None:
        ctrl = MeridianServiceController()
        self.assertIsNotNone(create_app(ctrl))

        tid_a = str(uuid.uuid4())
        tid_b = str(uuid.uuid4())
        ctx_a = ctrl.build_tenant_context(tid_a)
        ctx_b = ctrl.build_tenant_context(tid_b)

        res_a = ctrl.ingest_ddl_for_tenant(
            ctx_a,
            "CREATE TABLE users (id INT PRIMARY KEY); CREATE TABLE orders (id INT PRIMARY KEY, user_id INT);",
            dialect="mysql",
        )
        self.assertEqual(res_a["table_count"], 2)
        self.assertEqual(res_a["edge_count"], 1)
        self.assertTrue(res_a["cache_key"].startswith(f"t:{tid_a}:join_graph:"))
        # Tenant B has nothing in cache
        self.assertIsNone(ctrl.cache.get(ctx_b, "join_graph", "latest"))


if __name__ == "__main__":
    unittest.main()
