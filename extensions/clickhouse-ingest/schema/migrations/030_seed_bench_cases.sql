-- RERUNNABLE
-- Seeds bench_cases (schema/91) with the case names a request can carry, generated with
--   spyre-bench plan --catalog benchmarks --central <llm catalog> --purpose pr --tier extended --store none --json \
--     [--type quality --select model-correctness] | jq -r '.cases[].name'
-- from torch-spyre 17c8780e and hf-adapters a7801b7, keeping the names that match the request name pattern
-- ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$. 21 rows: torch-spyre perf 19, hf-adapters quality 2.
-- Left out: model cases (`<model>/config=...|mode=...`, with '/' and '=') a request cannot name; they are reached through a Selection.
-- Safe to run again: bench_cases keeps one row per (component, type, name), so a repeat adds nothing.
-- When a component gains or loses a case, add a migration with the new rows (ReplacingMergeTree keeps one per name).
INSERT INTO bench_cases (component, type, name) VALUES
    ('torch-spyre', 'perf', 'attention_decode'),
    ('torch-spyre', 'perf', 'attention_gqa_decode'),
    ('torch-spyre', 'perf', 'attention_gqa_prefill'),
    ('torch-spyre', 'perf', 'attention_prefill'),
    ('torch-spyre', 'perf', 'layernorm_prefill'),
    ('torch-spyre', 'perf', 'matmul_decode-n1024'),
    ('torch-spyre', 'perf', 'matmul_decode-n12800'),
    ('torch-spyre', 'perf', 'matmul_decode-n4096'),
    ('torch-spyre', 'perf', 'matmul_prefill-n1024'),
    ('torch-spyre', 'perf', 'matmul_prefill-n12800'),
    ('torch-spyre', 'perf', 'matmul_prefill-n4096'),
    ('torch-spyre', 'perf', 'mlp_decode'),
    ('torch-spyre', 'perf', 'mlp_linear_kn_t_decode'),
    ('torch-spyre', 'perf', 'mlp_linear_kn_t_prefill'),
    ('torch-spyre', 'perf', 'mlp_prefill'),
    ('torch-spyre', 'perf', 'pointwise_add_decode'),
    ('torch-spyre', 'perf', 'pointwise_add_prefill'),
    ('torch-spyre', 'perf', 'softmax_decode'),
    ('torch-spyre', 'perf', 'softmax_prefill'),
    ('hf-adapters', 'quality', 'eval_gsm8k_qwen3-0.6b_l50'),
    ('hf-adapters', 'quality', 'eval_mmlu_qwen3-0.6b_l50');
