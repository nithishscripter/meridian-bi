-- Snowflake-style Raw DDL fixture with composite primary/unique keys and polymorphic events.

CREATE TABLE analytics.workspaces (
    id VARCHAR(36) PRIMARY KEY,
    slug VARCHAR(120) NOT NULL,
    created_at TIMESTAMP_NTZ NOT NULL
);

CREATE TABLE analytics.invoices (
    org_id BIGINT NOT NULL,
    invoice_no VARCHAR(40) NOT NULL,
    workspace_id VARCHAR(36) NOT NULL REFERENCES analytics.workspaces(id),
    total_usd NUMBER(14, 2) NOT NULL,
    UNIQUE (org_id, invoice_no)
);

CREATE TABLE analytics.invoice_lines (
    line_id BIGINT PRIMARY KEY,
    org_id BIGINT NOT NULL,
    invoice_no VARCHAR(40) NOT NULL,
    sku_code VARCHAR(64) NOT NULL,
    line_amount_usd NUMBER(14, 2) NOT NULL
);

CREATE TABLE analytics.audit_events (
    event_id BIGINT PRIMARY KEY,
    entity_type VARCHAR(32) NOT NULL CHECK (entity_type IN ('Workspace')),
    entity_id VARCHAR(36) NOT NULL,
    actor_email VARCHAR(255) NOT NULL
);
