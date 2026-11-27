"""Zero-trust multi-tenant security: Envelope Encryption Vault & Tenant Isolation."""

from .isolation import (
    TenantContext,
    TenantIsolationError,
    TenantScopedCache,
    build_rls_session_sql,
    validate_tenant_id,
)
from .vault import (
    CredentialVault,
    EnvelopeCiphertext,
    KMSProvider,
    LocalDevEnvelopeKMS,
    RedactedSecret,
    VaultSecurityError,
)

__all__ = [
    "CredentialVault",
    "EnvelopeCiphertext",
    "KMSProvider",
    "LocalDevEnvelopeKMS",
    "RedactedSecret",
    "TenantContext",
    "TenantIsolationError",
    "TenantScopedCache",
    "VaultSecurityError",
    "build_rls_session_sql",
    "validate_tenant_id",
]
