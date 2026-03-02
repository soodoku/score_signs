#!/usr/bin/env python3
"""Compare regenerated CSVs against the bundle's CSVs within a small tolerance."""

from __future__ import annotations

import argparse
import math
import pathlib

import pandas as pd

# Exact match for most metrics; slightly looser for the logistic AUC.
PER_METRIC_TOL = {
    "random_pair_symmetric_logit_auc": 5e-5,
}
DEFAULT_TOL = 1e-12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-dir", type=pathlib.Path, required=True)
    parser.add_argument("--bundle-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    gen_metrics = pd.read_csv(args.generated_dir / "pairwise_cje_reanalysis_metrics.csv")
    ref_metrics = pd.read_csv(args.bundle_dir / "pairwise_cje_reanalysis_metrics.csv")
    gen_map = dict(zip(gen_metrics["metric"], gen_metrics["value"]))
    ref_map = dict(zip(ref_metrics["metric"], ref_metrics["value"]))

    failures = []
    for metric, ref_value in ref_map.items():
        gen_value = gen_map.get(metric)
        tol = PER_METRIC_TOL.get(metric, DEFAULT_TOL)
        if gen_value is None or not math.isfinite(gen_value) or abs(gen_value - ref_value) > tol:
            failures.append((metric, gen_value, ref_value, tol))

    gen_policy = pd.read_csv(args.generated_dir / "pairwise_cje_reanalysis_per_policy.csv")
    ref_policy = pd.read_csv(args.bundle_dir / "pairwise_cje_reanalysis_per_policy.csv")
    policy_cols = list(ref_policy.columns)
    if list(gen_policy.columns) != policy_cols or len(gen_policy) != len(ref_policy):
        failures.append(("per_policy_schema", list(gen_policy.columns), policy_cols, 0.0))
    else:
        for (_, gen_row), (_, ref_row) in zip(gen_policy.iterrows(), ref_policy.iterrows()):
            for col in policy_cols:
                gv = gen_row[col]
                rv = ref_row[col]
                if isinstance(rv, str):
                    if gv != rv:
                        failures.append((f"per_policy:{gen_row['policy']}:{col}", gv, rv, 0.0))
                else:
                    if abs(float(gv) - float(rv)) > DEFAULT_TOL:
                        failures.append((f"per_policy:{gen_row['policy']}:{col}", gv, rv, DEFAULT_TOL))

    if failures:
        print("Verification failed:")
        for metric, gen_value, ref_value, tol in failures:
            print(f"  {metric}: generated={gen_value!r}, reference={ref_value!r}, tol={tol}")
        raise SystemExit(1)

    print("Verification passed.")


if __name__ == "__main__":
    main()
