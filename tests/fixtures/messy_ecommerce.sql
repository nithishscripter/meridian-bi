-- Realistic messy e-commerce PostgreSQL schema with ZERO explicit FOREIGN KEY constraints.
-- Includes: role-playing addresses (billing + shipping), M:N bridge (order_tags),
-- polymorphic audit_logs (entity_type + entity_id), multi-fact chasm pair (orders + refunds),
-- and an anti-triviality trap (orders.quantity 1..10 vs countries.id 1..10).

CREATE TABLE public.regions (
    id INT NOT NULL,
    state_code VARCHAR(10) NOT NULL,
    country_code VARCHAR(4) NOT NULL
);

CREATE TABLE public.countries (
    id INT NOT NULL,
    iso_code VARCHAR(4) NOT NULL,
    country_name VARCHAR(100) NOT NULL
);

CREATE TABLE public.addresses (
    id BIGINT NOT NULL,
    region_id INT NOT NULL,
    postal_code VARCHAR(20),
    street_line VARCHAR(255)
);

CREATE TABLE public.accounts (
    id BIGINT NOT NULL,
    region_id INT NOT NULL,
    plan_tier VARCHAR(32) NOT NULL,
    email VARCHAR(255)
);

CREATE TABLE public.orders (
    order_id BIGSERIAL NOT NULL,
    account_id BIGINT NOT NULL,
    billing_address_id BIGINT NOT NULL,
    shipping_address_id BIGINT NOT NULL,
    quantity INT NOT NULL,
    amount NUMERIC(12, 2) NOT NULL,
    discount NUMERIC(12, 2) NOT NULL,
    status VARCHAR(32) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE public.refunds (
    refund_id BIGSERIAL NOT NULL,
    account_id BIGINT NOT NULL,
    original_order_id BIGINT NOT NULL,
    refund_amount NUMERIC(12, 2) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE public.tags (
    id INT NOT NULL,
    tag_name VARCHAR(64) NOT NULL
);

CREATE TABLE public.order_tags (
    order_id BIGINT NOT NULL,
    tag_id INT NOT NULL,
    tagged_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE public.audit_logs (
    log_id BIGSERIAL NOT NULL,
    entity_type VARCHAR(32) NOT NULL CHECK (entity_type IN ('Order', 'Account')),
    entity_id BIGINT NOT NULL,
    action VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
