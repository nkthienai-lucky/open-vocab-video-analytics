# Agent Guide (`open-vocab-video-analytics`)

- **Local Verification Gate (`< 30s`):** Run `./ops/verify.sh` before every commit/PR (`ruff format --check .`, `ruff check .` incl. `TID251`, `mypy --strict`, `pytest tests/unit tests/integration -q`).
- **Source Layout:** `src/ov_analytics/{errors,schemas}.py`, `runtime/` (`VramBudgetGovernor`, `nvml_probe`), `index/` (`SemanticVideoIndex`), `masks/` (`rle`, `memory_policy`), `adapters/`, `pipeline/`.
- **Environment Rule:** Never place git worktrees or `.venv --extra gpu` under `/tmp` (`tmpfs`); always keep them on `/dev/sdd`.
- **Rust Extension (`cv_edge_sdk_rs`):** Build wheel via `uvx --from 'maturin>=1.7,<2.0' maturin build --release ...` into `.venv` (never `uv run --with maturin maturin develop`).
- **Benchmark Integrity:** Only write directly observed hardware/benchmark numbers with Git SHA and artifact path into `STATUS.md`; log incidents in `LESSONS.md`.
