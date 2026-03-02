# Pairwise CJE replication bundle

This bundle reproduces the empirical numbers reported in **From Scores to Signs: Pairwise Win-Rate Estimation with Calibrated LLM Judges** using the public CJE Arena sample.

## What is included

- `download_cje_sample.py` downloads the public sample files from `cimo-labs/cje`.
- `reanalyze_pairwise_cje.py` recomputes the pointwise, pairwise, and same-prompt metrics used in the paper.
- `verify_against_bundle.py` compares regenerated outputs to the bundled CSV files with a small tolerance.
- `build_pairwise_cje_paper.sh` recompiles the LaTeX paper.
- `requirements.txt` lists the Python packages used by the analysis script.

## Files expected from the public sample

The analysis only needs four files from the public Arena sample:

- `fresh_draws/base_responses.jsonl`
- `probe_slice/clone_probe.jsonl`
- `probe_slice/parallel_universe_prompt_probe.jsonl`
- `probe_slice/unhelpful_probe.jsonl`

The downloader script places them into a flat local directory as:

- `base_responses.jsonl`
- `clone_probe.jsonl`
- `parallel_universe_prompt_probe.jsonl`
- `unhelpful_probe.jsonl`

The analysis script accepts either layout.

## Quick start

```bash
python3 download_cje_sample.py --out-dir data/cje_public_sample
python3 reanalyze_pairwise_cje.py \
  --data-dir data/cje_public_sample \
  --out-dir outputs
python3 verify_against_bundle.py \
  --generated-dir outputs \
  --bundle-dir ..
```

This creates:

- `pairwise_cje_reanalysis_metrics.csv`
- `pairwise_cje_reanalysis_per_policy.csv`
- `pairwise_cje_generated_tables.tex`
- `pairwise_cje_reanalysis_summary.txt`

## Rebuild the paper

From this directory:

```bash
bash build_pairwise_cje_paper.sh ..
```

That recompiles `../pairwise_cje_paper.tex` into `../pairwise_cje_paper.pdf`.

## Notes on exact reproducibility

Most metrics reproduce exactly down to machine precision. One tiny nuisance is the symmetric-logistic AUC, which can vary in the fifth decimal place depending on the exact library version and whether the score is taken from probabilities or margins. The paper only reports that quantity rounded to three decimals, so the scientific claim is unaffected. The verification script therefore uses a small tolerance.

## Metric conventions used in the scripts

The all-pairs construction follows the same orientation used in the paper bundle:

- responses are paired in dataset order with `i < j`
- the pairwise judge signal is `D_ij = S_j - S_i`
- the pairwise oracle outcome is `Y_ij = 1{Q_j > Q_i}`

This choice reproduces the bundled CSV definitions, including the conditional quantities by sign of `D_ij`.

For the same-prompt probe comparisons:

- the base policy is compared against each probe policy on matched `prompt_id`
- oracle ties are dropped before computing the policy-pair counts
- the judge difference is `judge_base - judge_probe`
- the oracle outcome is `1{oracle_base > oracle_probe}`

That convention reproduces the same-prompt table and the per-policy summary in the paper.
