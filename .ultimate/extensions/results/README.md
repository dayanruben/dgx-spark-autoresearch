Read-only DGX Spark results tab showing the matched Qwen benchmark, cycle history, context and quality checks, and historical baselines.

## Actions (read-only)

- `results/summary` (`args: null`) reads `results/spark-*.json` for the matched comparison, plus cycle receipts, historical baselines, and `results/latest.md`.
- `results/detail` (`args: "<filename>.json"`): Returns the formatted JSON (or raw text + parse error) of one receipt in `results/`. Rejects path traversal and non-JSON filenames.

This extension performs only read-only filesystem access: no benchmark execution, no GPU allocations, no service changes, and no composer submission.
