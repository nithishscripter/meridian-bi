"""Per-Tenant Envelope Encryption Credential Vault (M0.4).

Implements zero-trust credential vaulting:
  - Every tenant DB credential is encrypted with a fresh random 256-bit Data
    Encryption Key (DEK).
  - The DEK is wrapped by an external KMSProvider (Cloud KMS / HashiCorp Vault
    in production, or LocalDevEnvelopeKMS in dev/CI).
  - Tenant ID is cryptographically bound as Additional Authenticated Data (AAD),
    preventing ciphertext transplant attacks across tenants.
  - Uses AES-256-GCM when `cryptography` is installed, and automatically falls
    back to authenticated Encrypt-then-MAC (SHA-256-CTR + HMAC-SHA256) in
    hermetic Python 3.11 stdlib-only environments.
  - Plaintext credentials are wrapped in `RedactedSecret` so logs/tracebacks
    never leak DSNs or passwords.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from typing import Optional, Protocol
from urllib.parse import urlparse

from meridian_bi.engine.dialects import DialectRegistry

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
except Exception:  # pragma: no cover - stdlib fallback when cryptography is absent
    _AESGCM = None


class VaultSecurityError(Exception):
    """Raised on decryption authentication failure, AAD mismatch, or invalid DSN."""


class RedactedSecret:
    """Wraps a sensitive string so repr()/str() never expose plaintext in logs."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "RedactedSecret(***)"

    def __str__(self) -> str:
        return "***REDACTED***"


@dataclass(frozen=True)
class EnvelopeCiphertext:
    ciphertext_b64: str
    wrapped_dek_b64: str
    nonce_b64: str
    tag_b64: str
    aad_tenant_id: str
    kms_key_id: str
    algorithm: str
    key_version: int = 1


class KMSProvider(Protocol):
    """Abstract Key Management Service interface (Cloud KMS / HashiCorp Vault)."""

    @property
    def key_id(self) -> str: ...

    def wrap_dek(self, dek: bytes, aad: bytes) -> bytes: ...

    def unwrap_dek(self, wrapped_dek: bytes, aad: bytes) -> bytes: ...


def _ctr_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """Deterministic SHA-256 counter-mode keystream for stdlib fallback."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def _aead_encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> tuple[bytes, bytes, str]:
    """Authenticated encryption: AES-256-GCM if available, else EtM-SHA256-CTR."""
    if _AESGCM is not None:
        ct_and_tag = _AESGCM(key).encrypt(nonce, plaintext, aad)
        return ct_and_tag[:-16], ct_and_tag[-16:], "AES-256-GCM"

    enc_key = hashlib.sha256(key + b":enc").digest()
    mac_key = hashlib.sha256(key + b":mac").digest()
    stream = _ctr_keystream(enc_key, nonce, len(plaintext))
    ciphertext = bytes(a ^ b for a, b in zip(plaintext, stream))
    tag = hmac.new(mac_key, aad + b"|" + nonce + b"|" + ciphertext, hashlib.sha256).digest()
    return ciphertext, tag, "STDLIB-ETM-SHA256"


def _aead_decrypt(
    key: bytes,
    nonce: bytes,
    ciphertext: bytes,
    tag: bytes,
    aad: bytes,
    algorithm: str,
) -> bytes:
    if algorithm == "AES-256-GCM":
        if _AESGCM is None:
            raise VaultSecurityError("AES-256-GCM ciphertext requires 'cryptography' package.")
        try:
            return _AESGCM(key).decrypt(nonce, ciphertext + tag, aad)
        except Exception as exc:
            raise VaultSecurityError("AES-256-GCM authentication failed (tampered or wrong tenant AAD).") from exc

    if algorithm == "STDLIB-ETM-SHA256":
        enc_key = hashlib.sha256(key + b":enc").digest()
        mac_key = hashlib.sha256(key + b":mac").digest()
        expected_tag = hmac.new(mac_key, aad + b"|" + nonce + b"|" + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_tag, tag):
            raise VaultSecurityError("HMAC verification failed (ciphertext tampered or wrong tenant AAD).")
        stream = _ctr_keystream(enc_key, nonce, len(ciphertext))
        return bytes(a ^ b for a, b in zip(ciphertext, stream))

    raise VaultSecurityError(f"Unsupported envelope encryption algorithm '{algorithm}'.")


class LocalDevEnvelopeKMS:
    """In-memory / local dev KMS provider wrapping DEKs with a 256-bit KEK."""

    def __init__(self, master_key: Optional[bytes] = None, key_id: str = "kms://local-dev/meridian-kek-v1") -> None:
        self._key_id = key_id
        self._kek = master_key if master_key is not None else secrets.token_bytes(32)
        if len(self._kek) != 32:
            raise ValueError("KMS master key must be exactly 32 bytes (256 bits).")

    @property
    def key_id(self) -> str:
        return self._key_id

    def wrap_dek(self, dek: bytes, aad: bytes) -> bytes:
        nonce = secrets.token_bytes(12)
        ct, tag, algo = _aead_encrypt(self._kek, nonce, dek, b"wrap:" + aad)
        header = algo.encode("ascii")
        return bytes([len(header)]) + header + nonce + bytes([len(tag)]) + tag + ct

    def unwrap_dek(self, wrapped_dek: bytes, aad: bytes) -> bytes:
        try:
            algo_len = wrapped_dek[0]
            algo = wrapped_dek[1 : 1 + algo_len].decode("ascii")
            pos = 1 + algo_len
            nonce = wrapped_dek[pos : pos + 12]
            pos += 12
            tag_len = wrapped_dek[pos]
            pos += 1
            tag = wrapped_dek[pos : pos + tag_len]
            ct = wrapped_dek[pos + tag_len :]
        except Exception as exc:
            raise VaultSecurityError("Malformed wrapped DEK payload.") from exc
        return _aead_decrypt(self._kek, nonce, ct, tag, b"wrap:" + aad, algo)


ALLOWED_DSN_SCHEMES: dict[str, tuple[str, ...]] = {
    "postgres": ("postgres", "postgresql", "postgresql+psycopg", "postgresql+asyncpg"),
    "mysql": ("mysql", "mysql+pymysql", "mysql+aiomysql"),
    "mariadb": ("mariadb", "mariadb+pymysql", "mysql", "mysql+pymysql"),
    "oracle": ("oracle", "oracle+oracledb", "oracle+cx_oracle"),
    "mssql": ("mssql", "mssql+pyodbc", "mssql+pymssql", "sqlserver"),
    "sqlite": ("sqlite", "sqlite+aiosqlite"),
    "snowflake": ("snowflake",),
    "bigquery": ("bigquery",),
    "clickhouse": ("clickhouse", "clickhouse+http", "clickhouse+native"),
    "duckdb": ("duckdb",),
}

_DISALLOWED_ADMIN_USERS = re.compile(r"^(root|sa|sys|system|postgres|admin|superuser)$", re.IGNORECASE)


class CredentialVault:
    """High-level envelope encryption service for multi-tenant customer DB DSNs."""

    def __init__(self, kms: KMSProvider, key_version: int = 1) -> None:
        self.kms = kms
        self.key_version = key_version

    @staticmethod
    def validate_dsn(dsn: str, dialect: str, strict_read_only_user: bool = False) -> None:
        profile = DialectRegistry.get(dialect)
        parsed = urlparse(dsn)
        scheme = parsed.scheme.lower()
        allowed = ALLOWED_DSN_SCHEMES.get(profile.canonical_name, ())
        if scheme not in allowed:
            raise VaultSecurityError(
                f"DSN scheme '{scheme}' is incompatible with dialect '{profile.canonical_name}'. "
                f"Expected one of {allowed}."
            )
        if strict_read_only_user and parsed.username and _DISALLOWED_ADMIN_USERS.match(parsed.username):
            raise VaultSecurityError(
                f"Privileged DB user '{parsed.username}' rejected; provision a dedicated read-only BI role."
            )

    def encrypt_dsn(
        self,
        tenant_id: str,
        dsn: str,
        dialect: str,
        strict_read_only_user: bool = False,
    ) -> EnvelopeCiphertext:
        self.validate_dsn(dsn, dialect, strict_read_only_user=strict_read_only_user)
        aad = f"tenant:{tenant_id}|dialect:{DialectRegistry.get(dialect).canonical_name}".encode("utf-8")
        dek = secrets.token_bytes(32)
        nonce = secrets.token_bytes(12)
        ciphertext, tag, algo = _aead_encrypt(dek, nonce, dsn.encode("utf-8"), aad)
        wrapped_dek = self.kms.wrap_dek(dek, aad)
        return EnvelopeCiphertext(
            ciphertext_b64=base64.b64encode(ciphertext).decode("ascii"),
            wrapped_dek_b64=base64.b64encode(wrapped_dek).decode("ascii"),
            nonce_b64=base64.b64encode(nonce).decode("ascii"),
            tag_b64=base64.b64encode(tag).decode("ascii"),
            aad_tenant_id=tenant_id,
            kms_key_id=self.kms.key_id,
            algorithm=algo,
            key_version=self.key_version,
        )

    def decrypt_dsn(
        self,
        tenant_id: str,
        dialect: str,
        envelope: EnvelopeCiphertext,
    ) -> RedactedSecret:
        if envelope.aad_tenant_id != tenant_id:
            raise VaultSecurityError(
                f"Tenant mismatch: envelope belongs to '{envelope.aad_tenant_id}', requested by '{tenant_id}'."
            )
        aad = f"tenant:{tenant_id}|dialect:{DialectRegistry.get(dialect).canonical_name}".encode("utf-8")
        wrapped_dek = base64.b64decode(envelope.wrapped_dek_b64)
        ciphertext = base64.b64decode(envelope.ciphertext_b64)
        nonce = base64.b64decode(envelope.nonce_b64)
        tag = base64.b64decode(envelope.tag_b64)

        dek = self.kms.unwrap_dek(wrapped_dek, aad)
        plaintext = _aead_decrypt(dek, nonce, ciphertext, tag, aad, envelope.algorithm)
        return RedactedSecret(plaintext.decode("utf-8"))
