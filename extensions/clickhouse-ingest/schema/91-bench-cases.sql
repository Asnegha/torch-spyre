-- The case names each component's benchmarks expand to, per measurement type, for the dashboard's spyre-bench Launch
-- page (its Cases dropdown, and the check that a typed case exists). No file in a component's repository lists them: the
-- engine generates them from the bundles the component adopts (`spyre-bench plan`), so they are loaded here and refreshed
-- by a migration when a component adds or removes a case, which is rare.
-- Only names a request can carry are listed: a model case (`<model>/config=...|mode=...`, with '/' and '=') cannot be named in a
-- request and is reached through a Selection.
-- One row per (component, type, name); a reload replaces a row rather than adding a second.
CREATE TABLE IF NOT EXISTS bench_cases
(
    component       LowCardinality(String),
    type            LowCardinality(String),        -- perf | quality
    name            String,
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_component CHECK component != '',
    CONSTRAINT chk_type      CHECK type IN ('perf', 'quality'),
    CONSTRAINT chk_name      CHECK name != ''
)
ENGINE = ReplacingMergeTree(audit_timestamp)
ORDER BY (component, type, name);

-- The cases in force, one row each.
CREATE VIEW IF NOT EXISTS v_bench_cases AS
SELECT component, type, name
FROM bench_cases FINAL;
