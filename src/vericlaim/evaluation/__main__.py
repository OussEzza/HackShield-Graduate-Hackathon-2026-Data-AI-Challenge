"""Module entrypoint (`python -m vericlaim.evaluation`) to regenerate evaluation artifacts."""

from __future__ import annotations

import json

from vericlaim.evaluation.runner import run_full_evaluation


def main() -> None:
    """Execute the full benchmark suite and print compact summary metrics."""
    summary = run_full_evaluation()
    compact = {
        suite: summary[suite]["summary"]
        for suite in ("starter_synthetic", "independent_holdout", "perturbation_suite")
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
