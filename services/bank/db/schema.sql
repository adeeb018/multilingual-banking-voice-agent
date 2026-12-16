-- SIMULATED BANK - DEMO DATA.
-- Loaded from the organisers' mock data plus a synthetic T-PIN hash.
-- Safe to run repeatedly. To pick up a changed table definition, recreate the
-- database; CREATE TABLE IF NOT EXISTS will not alter an existing table.

CREATE TABLE IF NOT EXISTS account_types (
    account_type    text PRIMARY KEY,
    debit_card_name text NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id text PRIMARY KEY CHECK (customer_id ~ '^CIF[0-9]+$'),
    full_name   text NOT NULL,
    mobile_no   text NOT NULL UNIQUE CHECK (mobile_no ~ '^[0-9]{10}$'),
    tpin_hash   text NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    account_no   text PRIMARY KEY CHECK (account_no ~ '^[0-9]+$'),
    customer_id  text NOT NULL REFERENCES customers,
    slot         smallint NOT NULL CHECK (slot BETWEEN 1 AND 3),
    account_type text NOT NULL REFERENCES account_types,
    balance      numeric(14, 2) NOT NULL,
    UNIQUE (customer_id, slot)
);

CREATE TABLE IF NOT EXISTS fixed_deposits (
    fd_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id   text NOT NULL REFERENCES customers,
    amount        numeric(14, 2) NOT NULL CHECK (amount > 0),
    interest_rate numeric(5, 2) NOT NULL CHECK (interest_rate > 0 AND interest_rate < 100),
    maturity_date date NOT NULL
);

CREATE TABLE IF NOT EXISTS loans (
    loan_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id   text NOT NULL REFERENCES customers,
    outstanding   numeric(14, 2) NOT NULL CHECK (outstanding >= 0),
    emi_amount    numeric(14, 2) NOT NULL CHECK (emi_amount > 0),
    emis_paid     integer NOT NULL CHECK (emis_paid >= 0),
    emis_left     integer NOT NULL CHECK (emis_left >= 0),
    next_emi_date date NOT NULL
);

-- One table for both card types. Controls exist only on debit cards and the
-- credit fields only on credit cards; the CHECK keeps the two from mixing.
CREATE TABLE IF NOT EXISTS cards (
    card_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id       text NOT NULL REFERENCES customers,
    card_type         text NOT NULL CHECK (card_type IN ('debit', 'credit')),
    last4             char(4) NOT NULL CHECK (last4 ~ '^[0-9]{4}$'),
    variant           text,
    status            text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'blocked')),
    linked_account_no text REFERENCES accounts,
    ecom_enabled      boolean,
    pos_enabled       boolean,
    atm_enabled       boolean,
    credit_limit      numeric(14, 2),
    outstanding       numeric(14, 2),
    bill_date         date,
    due_date          date,
    UNIQUE (customer_id, card_type, last4),
    CHECK (
        (card_type = 'debit'
            AND linked_account_no IS NOT NULL
            AND ecom_enabled IS NOT NULL AND pos_enabled IS NOT NULL AND atm_enabled IS NOT NULL
            AND credit_limit IS NULL AND outstanding IS NULL AND bill_date IS NULL AND due_date IS NULL)
        OR
        (card_type = 'credit'
            AND linked_account_no IS NULL
            AND ecom_enabled IS NULL AND pos_enabled IS NULL AND atm_enabled IS NULL
            AND credit_limit IS NOT NULL AND outstanding IS NOT NULL
            AND bill_date IS NOT NULL AND due_date IS NOT NULL)
    )
);

CREATE TABLE IF NOT EXISTS transactions (
    txn_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    account_no  text NOT NULL REFERENCES accounts,
    txn_date    date NOT NULL,
    description text NOT NULL,
    txn_type    text NOT NULL CHECK (txn_type IN ('credit', 'debit')),
    amount      numeric(14, 2) NOT NULL CHECK (amount > 0)
);

-- An applied mutation and its card update are committed in one transaction.
CREATE TABLE IF NOT EXISTS bank_actions (
    idempotency_key text PRIMARY KEY,
    customer_id     text NOT NULL REFERENCES customers,
    card_id         bigint NOT NULL REFERENCES cards,
    operation       text NOT NULL,
    channel         text,
    enabled         boolean,
    reference_id    text NOT NULL UNIQUE,
    applied_at      timestamptz NOT NULL DEFAULT now(),
    CHECK (
        (operation = 'block' AND channel IS NULL AND enabled IS NULL)
        OR (operation = 'set_control' AND channel IS NOT NULL
            AND channel IN ('ECOM', 'POS', 'ATM') AND enabled IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS transactions_account_date_idx
    ON transactions (account_no, txn_date DESC, txn_id DESC);
CREATE INDEX IF NOT EXISTS accounts_customer_idx ON accounts (customer_id);
CREATE INDEX IF NOT EXISTS cards_customer_idx ON cards (customer_id);
CREATE INDEX IF NOT EXISTS fixed_deposits_customer_idx ON fixed_deposits (customer_id);
CREATE INDEX IF NOT EXISTS loans_customer_idx ON loans (customer_id);

-- One row per turn, mirroring contracts.audit.AuditRecord. Enum-valued
-- columns are plain text until the shared enums are merged. Every value is
-- masked before it gets here; no PIN, OTP, CVV, or full card or account number.
CREATE TABLE IF NOT EXISTS audit_log (
    audit_id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    recorded_at          timestamptz NOT NULL DEFAULT now(),
    schema_version       smallint NOT NULL DEFAULT 1,
    layer                text NOT NULL CHECK (layer IN ('voice', 'conversation', 'control')),

    call_session_id      text NOT NULL,
    turn_id              text,
    occurred_at          timestamptz NOT NULL,
    channel              text NOT NULL,

    auth_level           text NOT NULL,
    auth_method          text,
    auth_id              text,

    masked_transcript    text NOT NULL DEFAULT '',
    language             text,
    stt_confidence       real CHECK (stt_confidence BETWEEN 0 AND 1),

    intent               text,
    intent_confidence    real CHECK (intent_confidence BETWEEN 0 AND 1),
    router_decision      text,
    handler              text,
    response_type        text,

    operation_requested  text,
    masked_parameters    jsonb NOT NULL DEFAULT '{}',
    action_id            text,
    approval_id          text,

    policy_decision      text CHECK (policy_decision IN ('allowed', 'denied')),
    policy_rule          text,
    confirmation_status  text NOT NULL DEFAULT 'not_required'
        CHECK (confirmation_status IN ('not_required', 'pending', 'confirmed', 'declined', 'expired')),
    bank_result          text CHECK (bank_result IN ('success', 'failed', 'timeout', 'unknown')),
    reference_id         text,

    retrieval_source     text,
    retrieved_source_ids text[] NOT NULL DEFAULT '{}',

    redactions_applied   integer NOT NULL DEFAULT 0 CHECK (redactions_applied >= 0),
    escalation_target    text,
    handoff_id           text,
    turn_latency_ms      integer CHECK (turn_latency_ms >= 0),

    bank_mode            text NOT NULL DEFAULT 'simulated' CHECK (bank_mode = 'simulated')
);

CREATE INDEX IF NOT EXISTS audit_log_session_idx ON audit_log (call_session_id, occurred_at);

CREATE OR REPLACE FUNCTION audit_log_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only: % is not allowed', TG_OP;
END;
$$;

CREATE OR REPLACE TRIGGER audit_log_no_update_delete
    BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_append_only();

CREATE OR REPLACE TRIGGER audit_log_no_truncate
    BEFORE TRUNCATE ON audit_log
    FOR EACH STATEMENT EXECUTE FUNCTION audit_log_append_only();
