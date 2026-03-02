#!/usr/bin/env python3
"""Recompute the empirical metrics for the pairwise CJE note/paper.

This script reproduces the two CSV outputs used in the paper bundle:
- pairwise_cje_reanalysis_metrics.csv
- pairwise_cje_reanalysis_per_policy.csv

It also writes a small LaTeX tables file and a human-readable text summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

PROBE_POLICIES = ["clone", "parallel_universe_prompt", "unhelpful"]


@dataclass(frozen=True)
class Paths:
    base: pathlib.Path
    clone_probe: pathlib.Path
    parallel_probe: pathlib.Path
    unhelpful_probe: pathlib.Path


def resolve_data_paths(data_dir: pathlib.Path) -> Paths:
    flat = {
        "base": data_dir / "base_responses.jsonl",
        "clone": data_dir / "clone_probe.jsonl",
        "parallel": data_dir / "parallel_universe_prompt_probe.jsonl",
        "unhelpful": data_dir / "unhelpful_probe.jsonl",
    }
    nested = {
        "base": data_dir / "fresh_draws" / "base_responses.jsonl",
        "clone": data_dir / "probe_slice" / "clone_probe.jsonl",
        "parallel": data_dir / "probe_slice" / "parallel_universe_prompt_probe.jsonl",
        "unhelpful": data_dir / "probe_slice" / "unhelpful_probe.jsonl",
    }
    if all(path.exists() for path in flat.values()):
        return Paths(flat["base"], flat["clone"], flat["parallel"], flat["unhelpful"])
    if all(path.exists() for path in nested.values()):
        return Paths(nested["base"], nested["clone"], nested["parallel"], nested["unhelpful"])
    missing = [str(path) for path in flat.values() if not path.exists()] + [str(path) for path in nested.values() if not path.exists()]
    raise FileNotFoundError(
        "Could not find the expected CJE sample files in flat or nested layout. Missing examples include: "
        + ", ".join(missing[:4])
    )


def load_jsonl(path: pathlib.Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    return center - half, center + half


def tie_aware_c_index(signal: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean(np.where(signal > 0, outcome, np.where(signal < 0, 1.0 - outcome, 0.5))))


def fit_symmetric_logit(signal: np.ndarray, outcome: np.ndarray) -> Tuple[float, float, float]:
    # This configuration matches the bundled beta and Brier score exactly.
    model = LogisticRegression(
        fit_intercept=False,
        penalty="l2",
        C=2.0,
        solver="lbfgs",
        max_iter=10000,
    )
    model.fit(signal.reshape(-1, 1), outcome)
    beta = float(model.coef_[0, 0])
    probs = model.predict_proba(signal.reshape(-1, 1))[:, 1]
    auc = float(roc_auc_score(outcome, probs))
    brier = float(brier_score_loss(outcome, probs))
    return beta, auc, brier


def compute_pointwise_metrics(base_labeled: pd.DataFrame) -> Dict[str, float]:
    judge = base_labeled["judge_score"].astype(float).to_numpy()
    oracle = base_labeled["oracle_label"].astype(float).to_numpy()
    metrics: Dict[str, float] = {}
    metrics["base_labeled_n"] = float(len(base_labeled))
    metrics["pointwise_pearson_r"] = float(np.corrcoef(judge, oracle)[0, 1])
    metrics["pointwise_spearman_rho"] = float(stats.spearmanr(judge, oracle).statistic)
    metrics["pointwise_kendall_tau"] = float(stats.kendalltau(judge, oracle).statistic)
    metrics["pointwise_mae_identity"] = float(np.mean(np.abs(judge - oracle)))
    metrics["pointwise_rmse_identity"] = float(np.sqrt(np.mean((judge - oracle) ** 2)))
    metrics["pointwise_r2_identity"] = float(1.0 - np.sum((oracle - judge) ** 2) / np.sum((oracle - oracle.mean()) ** 2))
    metrics["judge_mean"] = float(judge.mean())
    metrics["oracle_mean"] = float(oracle.mean())
    metrics["judge_sd"] = float(judge.std(ddof=1))
    metrics["oracle_sd"] = float(oracle.std(ddof=1))
    metrics["pct_judge_ge_0.85"] = float(np.mean(judge >= 0.85))
    metrics["pct_oracle_ge_0.85"] = float(np.mean(oracle >= 0.85))
    metrics["pct_judge_eq_0.85"] = float(np.mean(judge == 0.85))
    return metrics


def compute_random_pair_metrics(base_labeled: pd.DataFrame) -> Dict[str, float]:
    judge = base_labeled["judge_score"].astype(float).to_numpy()
    oracle = base_labeled["oracle_label"].astype(float).to_numpy()

    rows: List[Tuple[float, float, float]] = []
    for i, j in combinations(range(len(base_labeled)), 2):
        if oracle[i] == oracle[j]:
            continue
        # Orientation chosen to match the bundled CSVs: j - i.
        signal = float(judge[j] - judge[i])
        outcome = float(oracle[j] > oracle[i])
        gap = float(abs(oracle[j] - oracle[i]))
        rows.append((signal, outcome, gap))

    arr = np.array(rows, dtype=float)
    signal = arr[:, 0]
    outcome = arr[:, 1]
    gap = arr[:, 2]

    metrics: Dict[str, float] = {}
    metrics["random_pair_n"] = float(len(arr))
    metrics["random_pair_p_oracle_win_given_positive_margin"] = float(outcome[signal > 0].mean())
    metrics["random_pair_p_oracle_win_given_zero_margin"] = float(outcome[signal == 0].mean())
    metrics["random_pair_p_oracle_win_given_negative_margin"] = float(outcome[signal < 0].mean())

    nonzero = signal != 0
    nonzero_correct = (signal[nonzero] > 0) == (outcome[nonzero] == 1.0)
    metrics["random_pair_non_tie_accuracy"] = float(nonzero_correct.mean())
    ci_low, ci_high = wilson_interval(int(nonzero_correct.sum()), int(nonzero.sum()))
    metrics["random_pair_non_tie_accuracy_ci_low"] = float(ci_low)
    metrics["random_pair_non_tie_accuracy_ci_high"] = float(ci_high)
    metrics["random_pair_tie_aware_c_index"] = tie_aware_c_index(signal, outcome)

    large_gap = gap > 0.3
    metrics["random_pair_tie_aware_c_index_oracle_gap_gt_0.3"] = tie_aware_c_index(signal[large_gap], outcome[large_gap])
    large_gap_nonzero = large_gap & nonzero
    large_gap_correct = (signal[large_gap_nonzero] > 0) == (outcome[large_gap_nonzero] == 1.0)
    metrics["random_pair_non_tie_accuracy_oracle_gap_gt_0.3"] = float(large_gap_correct.mean())

    beta, auc, brier = fit_symmetric_logit(signal, outcome)
    metrics["random_pair_symmetric_logit_beta"] = beta
    metrics["random_pair_symmetric_logit_auc"] = auc
    metrics["random_pair_symmetric_logit_brier"] = brier
    return metrics


def compute_same_prompt_metrics(base_labeled: pd.DataFrame, probes: Dict[str, List[dict]]) -> Tuple[Dict[str, float], pd.DataFrame]:
    base_by_prompt = {row["prompt_id"]: row for row in base_labeled.to_dict(orient="records")}

    pair_rows: List[dict] = []
    per_policy_rows: List[dict] = []

    for policy, records in probes.items():
        policy_rows: List[dict] = []
        for record in records:
            base_row = base_by_prompt.get(record["prompt_id"])
            if base_row is None:
                continue
            if float(base_row["oracle_label"]) == float(record["oracle_label"]):
                continue
            row = {
                "policy": policy,
                "prompt_id": record["prompt_id"],
                "judge_diff": float(base_row["judge_score"] - record["judge_score"]),
                "oracle_diff": float(base_row["oracle_label"] - record["oracle_label"]),
            }
            row["oracle_base_win"] = float(row["oracle_diff"] > 0)
            policy_rows.append(row)
            pair_rows.append(row)

        policy_df = pd.DataFrame(policy_rows)
        non_tie = policy_df[policy_df["judge_diff"] != 0].copy()
        if len(non_tie) > 0:
            accuracy = float(((non_tie["judge_diff"] > 0).astype(float) == non_tie["oracle_base_win"]).mean())
        else:
            accuracy = float("nan")
        per_policy_rows.append(
            {
                "policy": policy,
                "n_oracle_pairs": int(len(policy_df)),
                "judge_tie_rate": float((policy_df["judge_diff"] == 0).mean()),
                "non_tie_n": int((policy_df["judge_diff"] != 0).sum()),
                "non_tie_accuracy": accuracy,
                "oracle_base_win_rate": float(policy_df["oracle_base_win"].mean()),
                "mean_judge_diff": float(policy_df["judge_diff"].mean()),
                "mean_oracle_diff": float(policy_df["oracle_diff"].mean()),
            }
        )

    pair_df = pd.DataFrame(pair_rows)
    per_policy_df = pd.DataFrame(per_policy_rows)
    non_tie = pair_df[pair_df["judge_diff"] != 0].copy()
    non_tie_correct = ((non_tie["judge_diff"] > 0).astype(float) == non_tie["oracle_base_win"]).astype(int)
    ci_low, ci_high = wilson_interval(int(non_tie_correct.sum()), int(len(non_tie_correct)))

    metrics = {
        "same_prompt_pair_n": float(len(pair_df)),
        "same_prompt_pair_tie_rate": float((pair_df["judge_diff"] == 0).mean()),
        "same_prompt_pair_non_tie_n": float((pair_df["judge_diff"] != 0).sum()),
        "same_prompt_pair_non_tie_accuracy": float(non_tie_correct.mean()),
        "same_prompt_pair_non_tie_accuracy_ci_low": float(ci_low),
        "same_prompt_pair_non_tie_accuracy_ci_high": float(ci_high),
        "same_prompt_pair_tie_aware_c_index": tie_aware_c_index(
            pair_df["judge_diff"].to_numpy(dtype=float),
            pair_df["oracle_base_win"].to_numpy(dtype=float),
        ),
    }
    return metrics, per_policy_df


def write_metrics_csv(metrics: Dict[str, float], out_path: pathlib.Path) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def write_tables_tex(metrics: Dict[str, float], per_policy: pd.DataFrame, out_path: pathlib.Path) -> None:
    def g(key: str) -> float:
        return float(metrics[key])

    with out_path.open("w", encoding="utf-8") as f:
        f.write("% Auto-generated by reanalyze_pairwise_cje.py\n")
        f.write("% Rounded for paper insertion.\n\n")

        f.write("% Pointwise table rows\n")
        pointwise_rows = [
            ("Oracle-labeled base responses", f"{int(g('base_labeled_n')):,}"),
            ("Pearson correlation", f"{g('pointwise_pearson_r'):.3f}"),
            ("Spearman correlation", f"{g('pointwise_spearman_rho'):.3f}"),
            ("Kendall tau", f"{g('pointwise_kendall_tau'):.3f}"),
            ("MAE of raw identity map", f"{g('pointwise_mae_identity'):.3f}"),
            ("RMSE of raw identity map", f"{g('pointwise_rmse_identity'):.3f}"),
            ("$R^2$ of raw identity map", f"{g('pointwise_r2_identity'):.3f}"),
            ("Mean judge score", f"{g('judge_mean'):.3f}"),
            ("Mean oracle score", f"{g('oracle_mean'):.3f}"),
            ("Judge standard deviation", f"{g('judge_sd'):.3f}"),
            ("Oracle standard deviation", f"{g('oracle_sd'):.3f}"),
            ("Share with judge score $\\ge 0.85$", f"{g('pct_judge_ge_0.85'):.3f}"),
            ("Share with oracle label $\\ge 0.85$", f"{g('pct_oracle_ge_0.85'):.3f}"),
            ("Share with judge score exactly $0.85$", f"{g('pct_judge_eq_0.85'):.3f}"),
        ]
        for label, value in pointwise_rows:
            f.write(f"{label} & {value} \\\n")
        f.write("\n")

        f.write("% Pairwise table rows\n")
        pairwise_rows = [
            ("Oracle-comparable unordered pairs", f"{int(g('random_pair_n')):,}"),
            ("$\\Pr(\\text{oracle higher} \\mid D_{ij} > 0)$", f"{g('random_pair_p_oracle_win_given_positive_margin'):.3f}"),
            ("$\\Pr(\\text{oracle higher} \\mid D_{ij} = 0)$", f"{g('random_pair_p_oracle_win_given_zero_margin'):.3f}"),
            ("$\\Pr(\\text{oracle higher} \\mid D_{ij} < 0)$", f"{g('random_pair_p_oracle_win_given_negative_margin'):.3f}"),
            ("Accuracy when judge margin is non-zero", f"{g('random_pair_non_tie_accuracy'):.3f}"),
            ("Tie-aware concordance index", f"{g('random_pair_tie_aware_c_index'):.3f}"),
            ("Tie-aware concordance index for oracle gap $> 0.3$", f"{g('random_pair_tie_aware_c_index_oracle_gap_gt_0.3'):.3f}"),
            ("Accuracy for oracle gap $> 0.3$ and non-zero judge margin", f"{g('random_pair_non_tie_accuracy_oracle_gap_gt_0.3'):.3f}"),
            ("Symmetric logistic slope on $D_{ij}$", f"{g('random_pair_symmetric_logit_beta'):.3f}"),
            ("AUC of symmetric logistic fit", f"{g('random_pair_symmetric_logit_auc'):.3f}"),
            ("Brier score of symmetric logistic fit", f"{g('random_pair_symmetric_logit_brier'):.3f}"),
        ]
        for label, value in pairwise_rows:
            f.write(f"{label} & {value} \\\n")
        f.write("\n")

        f.write("% Same-prompt summary rows\n")
        same_prompt_rows = [
            ("Oracle-labeled same-prompt pairs", f"{int(g('same_prompt_pair_n')):,}"),
            ("Judge tie rate", f"{g('same_prompt_pair_tie_rate'):.3f}"),
            ("Non-tied judge comparisons", f"{int(g('same_prompt_pair_non_tie_n')):,}"),
            ("Accuracy on non-tied judge comparisons", f"{g('same_prompt_pair_non_tie_accuracy'):.3f}"),
            ("95\\% Wilson interval", f"[{g('same_prompt_pair_non_tie_accuracy_ci_low'):.3f}, {g('same_prompt_pair_non_tie_accuracy_ci_high'):.3f}]"),
            ("Tie-aware concordance index", f"{g('same_prompt_pair_tie_aware_c_index'):.3f}"),
        ]
        for label, value in same_prompt_rows:
            f.write(f"{label} & {value} \\\n")
        f.write("\n")

        f.write("% Per-policy same-prompt rows\n")
        for _, row in per_policy.iterrows():
            policy_name = row["policy"].replace("_", " ")
            f.write(
                f"{policy_name} & {int(row['n_oracle_pairs'])} & {row['judge_tie_rate']:.3f} & {int(row['non_tie_n'])} & "
                f"{row['non_tie_accuracy']:.3f} & {row['oracle_base_win_rate']:.3f} & {row['mean_judge_diff']:.3f} & {row['mean_oracle_diff']:.3f} \\\n"
            )



def write_summary(metrics: Dict[str, float], out_path: pathlib.Path) -> None:
    lines = [
        "Pairwise CJE public-sample reanalysis",
        "",
        f"Base labeled responses: {int(metrics['base_labeled_n'])}",
        f"Pointwise Pearson r: {metrics['pointwise_pearson_r']:.3f}",
        f"Pointwise Spearman rho: {metrics['pointwise_spearman_rho']:.3f}",
        f"All-pairs non-tie accuracy: {metrics['random_pair_non_tie_accuracy']:.3f}",
        f"All-pairs tie-aware concordance index: {metrics['random_pair_tie_aware_c_index']:.3f}",
        f"Same-prompt non-tie accuracy: {metrics['same_prompt_pair_non_tie_accuracy']:.3f}",
        f"Same-prompt tie rate: {metrics['same_prompt_pair_tie_rate']:.3f}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    paths = resolve_data_paths(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base = load_jsonl(paths.base)
    base_labeled = pd.DataFrame([row for row in base if "oracle_label" in row])
    probes = {
        "clone": load_jsonl(paths.clone_probe),
        "parallel_universe_prompt": load_jsonl(paths.parallel_probe),
        "unhelpful": load_jsonl(paths.unhelpful_probe),
    }

    metrics = {}
    metrics.update(compute_pointwise_metrics(base_labeled))
    metrics.update(compute_random_pair_metrics(base_labeled))
    same_prompt_metrics, per_policy = compute_same_prompt_metrics(base_labeled, probes)
    metrics.update(same_prompt_metrics)

    metrics_path = args.out_dir / "pairwise_cje_reanalysis_metrics.csv"
    per_policy_path = args.out_dir / "pairwise_cje_reanalysis_per_policy.csv"
    tables_path = args.out_dir / "pairwise_cje_generated_tables.tex"
    summary_path = args.out_dir / "pairwise_cje_reanalysis_summary.txt"

    write_metrics_csv(metrics, metrics_path)
    per_policy.to_csv(per_policy_path, index=False)
    write_tables_tex(metrics, per_policy, tables_path)
    write_summary(metrics, summary_path)

    print(f"Wrote {metrics_path}")
    print(f"Wrote {per_policy_path}")
    print(f"Wrote {tables_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
