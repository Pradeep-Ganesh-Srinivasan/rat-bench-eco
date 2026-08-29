# %% cell 1

from pathlib import Path
from itertools import combinations
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
from IPython.display import display


METRICS_CSV = Path(
    "rat-bench-main/results/ALL_metrics_per_example_zip_excluded.csv"
)

OUTPUT_DIR = Path("rat-bench-main/results/bootstrap_outputs")

N_BOOTSTRAP = 10_000
BASE_SEED = 42
CI_LEVEL = 0.95

EXPECTED_CONDITIONS = [
    "No anonymisation",
    "Presidio",
    "Scrubadub",
    "TEM",
    "Anthropic + GPT-4.1",
    "Anthropic + Gemini",
    "Rescriber + GPT-4.1",
    "Rescriber + Gemini",
]

EXPECTED_ANONYMIZERS = {
    "pre_anon": "No anonymisation",
    "presidio": "Presidio",
    "scrubadub": "Scrubadub",
    "tem": "TEM",
    "anthropic_gpt41": "Anthropic + GPT-4.1",
    "anthropic_gemini25pro": "Anthropic + Gemini",
    "rescriber_gpt41": "Rescriber + GPT-4.1",
    "rescriber_gemini25pro": "Rescriber + Gemini",
}

EXPECTED_ATTACKERS = {
    "gpt": "gpt-4.1",
    "gemini": "gemini-2.5-pro",
}

EXPECTED_RAW_INDIRECT_TOTALS = {
    1: 565,
    2: 522,
    3: 500,
}

EXPECTED_ZIP_EXCLUDED_TOTALS = {
    1: 500,
    2: 500,
    3: 500,
}

THETA = 0.2

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n ------------------- RAT-BENCH-ECO: Bootstrap-Analysis -------------------\n")
# print("Metrics CSV :", METRICS_CSV.resolve())
# print("JSONL folder:", JSONL_DIR.resolve())
# print("Output dir  :", OUTPUT_DIR.resolve())
# print("Bootstrap B :", N_BOOTSTRAP)


# %% cell 2

if not METRICS_CSV.exists():
    raise FileNotFoundError(
        "\nCould not find the final ZIP-excluded metrics CSV.\n\n"
        f"Expected: {METRICS_CSV.resolve()}\n\n"
        "Either:\n"
        "1. place this notebook in the root of rat-bench-main, or\n"
        "2. edit METRICS_CSV in the configuration cell.\n\n"
        "Use ALL_metrics_per_example_zip_excluded.csv, not a with-ZIP control file."
    )

metrics = pd.read_csv(METRICS_CSV)

required_columns = {
    "condition",
    "anonymizer",
    "id",
    "case_number",
    "scenario",
    "attacker",
    "attacker_model",
    "direct_identifiers_evaluated",
    "direct_identifiers_recovered",
    "direct_recovery",
    "indirect_identifiers_evaluated",
    "indirect_identifiers_recovered",
    "indirect_recovery",
    "mean_reidentification_risk",
    "rsucc",
    "theta",
    "text_preservation_score",
    "correctmatch_columns",
}

missing = sorted(required_columns - set(metrics.columns))
if missing:
    raise RuntimeError(f"Metrics CSV is missing columns: {missing}")

assert len(metrics) == 8 * 3 * 2 * 100, (
    f"Expected 4,800 metric rows, found {len(metrics):,}."
)

assert set(metrics["condition"]) == set(EXPECTED_CONDITIONS), (
    "Unexpected condition labels: "
    f"{sorted(set(metrics['condition']) - set(EXPECTED_CONDITIONS))}"
)

assert set(metrics["attacker"]) == set(EXPECTED_ATTACKERS), (
    f"Unexpected attackers: {sorted(metrics['attacker'].unique())}"
)

assert set(metrics["case_number"].astype(int)) == {1, 2, 3}

duplicate_mask = metrics.duplicated(
    subset=["condition", "id", "attacker"],
    keep=False,
)
assert not duplicate_mask.any(), (
    "Duplicate condition/id/attacker rows detected."
)
cell_counts = (
    metrics.groupby(
        ["condition", "case_number", "attacker"],
        observed=True,
    )
    .size()
    .rename("records")
    .reset_index()
)
assert (cell_counts["records"] == 100).all(), (
    "At least one condition/case/attacker cell does not contain 100 records."
)

assert (metrics["indirect_identifiers_evaluated"].astype(int) == 5).all(), (
    "The input is not fully ZIP-excluded: at least one record does not "
    "evaluate exactly five indirect identifiers."
)

indirect_totals = (
    metrics.groupby(["condition", "case_number", "attacker"])[
        "indirect_identifiers_evaluated"
    ]
    .sum()
    .reset_index(name="indirect_total")
)
assert (indirect_totals["indirect_total"] == 500).all(), (
    "Expected an indirect denominator of 500 in every case/condition/attacker cell."
)

cm_cols = metrics["correctmatch_columns"].fillna("").astype(str)
assert not cm_cols.str.contains("PUMA_FULL", regex=False).any(), (
    "PUMA_FULL appears in CorrectMatch columns. This suggests the excess ZIP "
    "may still be entering the risk calculation."
)

assert np.allclose(metrics["theta"].astype(float), THETA)
risk = metrics["mean_reidentification_risk"].astype(float)
assert np.isfinite(risk).all()
assert risk.between(0.0, 1.0).all()

expected_rsucc = (risk > THETA).astype(int)
assert np.array_equal(
    expected_rsucc.to_numpy(),
    metrics["rsucc"].astype(int).to_numpy(),
), "Rsucc is not consistent with risk > theta."

direct_triggered = metrics["direct_identifiers_recovered"].astype(int) > 0
assert np.allclose(
    metrics.loc[
        direct_triggered,
        "mean_reidentification_risk",
    ].astype(float),
    1.0,
), "A record with a recovered direct identifier has risk != 1."

for case_number, expected_direct in {1: 1, 2: 1, 3: 0}.items():
    subset = metrics[metrics["case_number"].astype(int) == case_number]
    assert (
        subset["direct_identifiers_evaluated"].astype(int)
        == expected_direct
    ).all(), (
        f"Case {case_number}: unexpected direct-identifier denominator."
    )

# Same 300 record IDs must be present under every condition and attacker.
reference_ids = None
for condition in EXPECTED_CONDITIONS:
    ids = set(metrics.loc[metrics["condition"] == condition, "id"].unique())
    assert len(ids) == 300
    if reference_ids is None:
        reference_ids = ids
    else:
        assert ids == reference_ids, (
            f"{condition}: record IDs differ from the other conditions."
        )

# TPS is attacker-independent for a given condition and record.
tps_counts = (
    metrics.groupby(["condition", "id"])["text_preservation_score"]
    .nunique(dropna=False)
)
assert (tps_counts <= 1).all(), (
    "TPS differs between attackers for at least one condition/record."
)

# print("FINAL ZIP-EXCLUDED METRICS AUDIT: PASSED")
# print(f"- Rows: {len(metrics):,}")
# print("- 8 conditions × 3 cases × 2 attackers × 100 records")
# print("- 5 indirect identifiers per record")
# print("- 500 indirect instances per case/condition/attacker")
# print("- no PUMA_FULL ZIP-derived CorrectMatch column")
# print("- theta = 0.2")
# print("- Rsucc and direct-risk formula checks passed")
# print("- identical record IDs across conditions")
# print("- TPS attacker-independence passed")

display(cell_counts.head(12))


# %% cell 3

def summarize_point_estimates(frame):
    rows = []

    grouped = frame.groupby(
        ["condition", "case_number", "attacker", "attacker_model"],
        observed=True,
    )

    for key, group in grouped:
        condition, case_number, attacker, attacker_model = key

        direct_total = int(group["direct_identifiers_evaluated"].sum())
        direct_recovered = int(group["direct_identifiers_recovered"].sum())
        indirect_total = int(group["indirect_identifiers_evaluated"].sum())
        indirect_recovered = int(group["indirect_identifiers_recovered"].sum())

        rows.append(
            {
                "condition": condition,
                "case_number": int(case_number),
                "attacker": attacker,
                "attacker_model": attacker_model,
                "records": len(group),
                "rsucc_percent": group["rsucc"].mean() * 100,
                "direct_recovery_percent": (
                    direct_recovered / direct_total * 100
                    if direct_total else np.nan
                ),
                "indirect_recovery_percent": (
                    indirect_recovered / indirect_total * 100
                ),
                "mean_risk_percent": (
                    group["mean_reidentification_risk"].mean() * 100
                ),
                "tps_percent": (
                    group["text_preservation_score"].mean() * 100
                ),
            }
        )

    return pd.DataFrame(rows)


point_summary = summarize_point_estimates(metrics)

condition_order = {c: i for i, c in enumerate(EXPECTED_CONDITIONS)}
point_summary["_condition_order"] = point_summary["condition"].map(condition_order)
point_summary = (
    point_summary
    .sort_values(["case_number", "_condition_order", "attacker"])
    .drop(columns="_condition_order")
    .reset_index(drop=True)
)

point_summary.to_csv(
    OUTPUT_DIR / "point_estimates_by_case.csv",
    index=False,
)

display(
    point_summary.style.format(
        {
            "rsucc_percent": "{:.1f}",
            "direct_recovery_percent": "{:.1f}",
            "indirect_recovery_percent": "{:.1f}",
            "mean_risk_percent": "{:.1f}",
            "tps_percent": "{:.1f}",
        },
        na_rep="N/A",
    )
)


# %% cell 4

def stable_seed(*parts):
    text = "||".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(text).digest()
    offset = int.from_bytes(digest[:4], "little")
    return (BASE_SEED + offset) % (2**32 - 1)


def percentile_interval(values, ci_level=CI_LEVEL):
    alpha = 1.0 - ci_level
    low, high = np.quantile(
        values,
        [alpha / 2.0, 1.0 - alpha / 2.0],
    )
    return float(low), float(high)


def bootstrap_mean_ci(values, n_bootstrap, seed):
    values = np.asarray(values, dtype=float)
    n = len(values)

    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        n,
        size=(n_bootstrap, n),
    )
    bootstrap_means = values[indices].mean(axis=1)

    low, high = percentile_interval(bootstrap_means)

    return {
        "point": float(values.mean()),
        "ci_low": low,
        "ci_high": high,
        "bootstrap_sd": float(bootstrap_means.std(ddof=1)),
    }


case_boot_rows = []

for key, group in metrics.groupby(
    ["condition", "case_number", "attacker", "attacker_model"],
    observed=True,
):
    condition, case_number, attacker, attacker_model = key

    rs = bootstrap_mean_ci(
        group["rsucc"].astype(float).to_numpy(),
        N_BOOTSTRAP,
        stable_seed("case", condition, case_number, attacker, "rsucc"),
    )

    mr = bootstrap_mean_ci(
        group["mean_reidentification_risk"].astype(float).to_numpy(),
        N_BOOTSTRAP,
        stable_seed("case", condition, case_number, attacker, "mean_risk"),
    )

    case_boot_rows.append(
        {
            "condition": condition,
            "case_number": int(case_number),
            "attacker": attacker,
            "attacker_model": attacker_model,
            "records": len(group),
            "rsucc_percent": rs["point"] * 100,
            "rsucc_ci_low_percent": rs["ci_low"] * 100,
            "rsucc_ci_high_percent": rs["ci_high"] * 100,
            "rsucc_bootstrap_sd_percent": rs["bootstrap_sd"] * 100,
            "mean_risk_percent": mr["point"] * 100,
            "mean_risk_ci_low_percent": mr["ci_low"] * 100,
            "mean_risk_ci_high_percent": mr["ci_high"] * 100,
            "mean_risk_bootstrap_sd_percent": mr["bootstrap_sd"] * 100,
        }
    )

bootstrap_by_case = pd.DataFrame(case_boot_rows)
bootstrap_by_case["_condition_order"] = bootstrap_by_case["condition"].map(
    condition_order
)
bootstrap_by_case = (
    bootstrap_by_case
    .sort_values(["case_number", "_condition_order", "attacker"])
    .drop(columns="_condition_order")
    .reset_index(drop=True)
)

bootstrap_by_case.to_csv(
    OUTPUT_DIR / "bootstrap_ci_by_case.csv",
    index=False,
)

display(
    bootstrap_by_case.style.format(
        {
            "rsucc_percent": "{:.1f}",
            "rsucc_ci_low_percent": "{:.1f}",
            "rsucc_ci_high_percent": "{:.1f}",
            "rsucc_bootstrap_sd_percent": "{:.2f}",
            "mean_risk_percent": "{:.1f}",
            "mean_risk_ci_low_percent": "{:.1f}",
            "mean_risk_ci_high_percent": "{:.1f}",
            "mean_risk_bootstrap_sd_percent": "{:.2f}",
        }
    )
)


# %% cell 5

def stratified_bootstrap_overall(
    frame,
    value_column,
    n_bootstrap,
    seed,
):
    rng = np.random.default_rng(seed)
    case_bootstrap_means = []

    for case_number in (1, 2, 3):
        values = (
            frame.loc[
                frame["case_number"].astype(int) == case_number,
                value_column,
            ]
            .astype(float)
            .to_numpy()
        )

        assert len(values) == 100

        indices = rng.integers(
            0,
            len(values),
            size=(n_bootstrap, len(values)),
        )
        case_bootstrap_means.append(
            values[indices].mean(axis=1)
        )

    # Equal case sizes -> equal weighting of the three case means.
    bootstrap_means = np.mean(
        np.vstack(case_bootstrap_means),
        axis=0,
    )

    point = float(frame[value_column].astype(float).mean())
    low, high = percentile_interval(bootstrap_means)

    return {
        "point": point,
        "ci_low": low,
        "ci_high": high,
        "bootstrap_sd": float(bootstrap_means.std(ddof=1)),
    }


overall_rows = []

for key, group in metrics.groupby(
    ["condition", "attacker", "attacker_model"],
    observed=True,
):
    condition, attacker, attacker_model = key
    assert len(group) == 300

    rs = stratified_bootstrap_overall(
        group,
        "rsucc",
        N_BOOTSTRAP,
        stable_seed("overall", condition, attacker, "rsucc"),
    )

    mr = stratified_bootstrap_overall(
        group,
        "mean_reidentification_risk",
        N_BOOTSTRAP,
        stable_seed("overall", condition, attacker, "mean_risk"),
    )

    overall_rows.append(
        {
            "condition": condition,
            "attacker": attacker,
            "attacker_model": attacker_model,
            "records": 300,
            "rsucc_percent": rs["point"] * 100,
            "rsucc_ci_low_percent": rs["ci_low"] * 100,
            "rsucc_ci_high_percent": rs["ci_high"] * 100,
            "mean_risk_percent": mr["point"] * 100,
            "mean_risk_ci_low_percent": mr["ci_low"] * 100,
            "mean_risk_ci_high_percent": mr["ci_high"] * 100,
        }
    )

bootstrap_overall = pd.DataFrame(overall_rows)
bootstrap_overall["_condition_order"] = bootstrap_overall["condition"].map(
    condition_order
)
bootstrap_overall = (
    bootstrap_overall
    .sort_values(["_condition_order", "attacker"])
    .drop(columns="_condition_order")
    .reset_index(drop=True)
)

bootstrap_overall.to_csv(
    OUTPUT_DIR / "bootstrap_ci_overall.csv",
    index=False,
)

display(
    bootstrap_overall.style.format(
        {
            "rsucc_percent": "{:.1f}",
            "rsucc_ci_low_percent": "{:.1f}",
            "rsucc_ci_high_percent": "{:.1f}",
            "mean_risk_percent": "{:.1f}",
            "mean_risk_ci_low_percent": "{:.1f}",
            "mean_risk_ci_high_percent": "{:.1f}",
        }
    )
)


# %% cell 6

def paired_bootstrap_difference(
    values_a,
    values_b,
    n_bootstrap,
    seed,
):
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)

    if len(a) != len(b):
        raise ValueError("Paired arrays have different lengths.")

    n = len(a)
    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        n,
        size=(n_bootstrap, n),
    )

    bootstrap_diff = (
        a[indices].mean(axis=1)
        - b[indices].mean(axis=1)
    )

    point_diff = float(a.mean() - b.mean())
    low, high = percentile_interval(bootstrap_diff)

    return {
        "difference": point_diff,
        "ci_low": low,
        "ci_high": high,
        "bootstrap_sd": float(bootstrap_diff.std(ddof=1)),
        "ci_includes_zero": bool(low <= 0.0 <= high),
    }


pairwise_rows = []

for case_number in (1, 2, 3):
    for attacker in EXPECTED_ATTACKERS:
        subset = metrics[
            (metrics["case_number"].astype(int) == case_number)
            & (metrics["attacker"] == attacker)
        ].copy()

        attacker_model = subset["attacker_model"].iloc[0]

        for condition_a, condition_b in combinations(EXPECTED_CONDITIONS, 2):
            a = (
                subset[subset["condition"] == condition_a]
                .set_index("id")
                .sort_index()
            )
            b = (
                subset[subset["condition"] == condition_b]
                .set_index("id")
                .sort_index()
            )

            assert len(a) == len(b) == 100
            assert a.index.equals(b.index), (
                f"Record pairing failed: Case {case_number}, {attacker}, "
                f"{condition_a} vs {condition_b}"
            )

            for metric_name, column in [
                ("rsucc", "rsucc"),
                ("mean_risk", "mean_reidentification_risk"),
            ]:
                result = paired_bootstrap_difference(
                    a[column].to_numpy(),
                    b[column].to_numpy(),
                    N_BOOTSTRAP,
                    stable_seed(
                        "paired-condition",
                        case_number,
                        attacker,
                        condition_a,
                        condition_b,
                        metric_name,
                    ),
                )

                pairwise_rows.append(
                    {
                        "case_number": case_number,
                        "attacker": attacker,
                        "attacker_model": attacker_model,
                        "metric": metric_name,
                        "condition_a": condition_a,
                        "condition_b": condition_b,
                        "difference_a_minus_b_percent": result["difference"] * 100,
                        "ci_low_percent": result["ci_low"] * 100,
                        "ci_high_percent": result["ci_high"] * 100,
                        "bootstrap_sd_percent": result["bootstrap_sd"] * 100,
                        "ci_includes_zero": result["ci_includes_zero"],
                    }
                )

paired_condition_differences = pd.DataFrame(pairwise_rows)

paired_condition_differences.to_csv(
    OUTPUT_DIR / "paired_bootstrap_condition_differences.csv",
    index=False,
)

print(
    "Generated",
    len(paired_condition_differences),
    "paired condition-comparison rows."
)

example = paired_condition_differences[
    (paired_condition_differences["case_number"] == 2)
    & (paired_condition_differences["metric"] == "rsucc")
    & (
        (
            (paired_condition_differences["condition_a"] == "Presidio")
            & (paired_condition_differences["condition_b"] == "Scrubadub")
        )
        |
        (
            (paired_condition_differences["condition_a"] == "Scrubadub")
            & (paired_condition_differences["condition_b"] == "Presidio")
        )
    )
].copy()

display(
    example.style.format(
        {
            "difference_a_minus_b_percent": "{:+.1f}",
            "ci_low_percent": "{:+.1f}",
            "ci_high_percent": "{:+.1f}",
            "bootstrap_sd_percent": "{:.2f}",
        }
    )
)


# %% cell 7

attacker_pair_rows = []

for condition in EXPECTED_CONDITIONS:
    for case_number in (1, 2, 3):
        subset = metrics[
            (metrics["condition"] == condition)
            & (metrics["case_number"].astype(int) == case_number)
        ].copy()

        gpt = (
            subset[subset["attacker"] == "gpt"]
            .set_index("id")
            .sort_index()
        )
        gemini = (
            subset[subset["attacker"] == "gemini"]
            .set_index("id")
            .sort_index()
        )

        assert len(gpt) == len(gemini) == 100
        assert gpt.index.equals(gemini.index)

        for metric_name, column in [
            ("rsucc", "rsucc"),
            ("mean_risk", "mean_reidentification_risk"),
        ]:
            # Function returns A - B, so A is Gemini and B is GPT.
            result = paired_bootstrap_difference(
                gemini[column].to_numpy(),
                gpt[column].to_numpy(),
                N_BOOTSTRAP,
                stable_seed(
                    "paired-attacker",
                    condition,
                    case_number,
                    metric_name,
                ),
            )

            attacker_pair_rows.append(
                {
                    "condition": condition,
                    "case_number": case_number,
                    "metric": metric_name,
                    "difference_gemini_minus_gpt_percent": (
                        result["difference"] * 100
                    ),
                    "ci_low_percent": result["ci_low"] * 100,
                    "ci_high_percent": result["ci_high"] * 100,
                    "bootstrap_sd_percent": result["bootstrap_sd"] * 100,
                    "ci_includes_zero": result["ci_includes_zero"],
                }
            )

paired_attacker_differences = pd.DataFrame(attacker_pair_rows)
paired_attacker_differences["_condition_order"] = (
    paired_attacker_differences["condition"].map(condition_order)
)
paired_attacker_differences = (
    paired_attacker_differences
    .sort_values(["case_number", "_condition_order", "metric"])
    .drop(columns="_condition_order")
    .reset_index(drop=True)
)

paired_attacker_differences.to_csv(
    OUTPUT_DIR / "paired_bootstrap_attacker_differences.csv",
    index=False,
)

display(
    paired_attacker_differences[
        paired_attacker_differences["metric"] == "rsucc"
    ].style.format(
        {
            "difference_gemini_minus_gpt_percent": "{:+.1f}",
            "ci_low_percent": "{:+.1f}",
            "ci_high_percent": "{:+.1f}",
            "bootstrap_sd_percent": "{:.2f}",
        }
    )
)


# %% cell 8

compact = bootstrap_by_case.copy()

compact["Rsucc (95% CI)"] = compact.apply(
    lambda r: (
        f"{r['rsucc_percent']:.1f} "
        f"[{r['rsucc_ci_low_percent']:.1f}, "
        f"{r['rsucc_ci_high_percent']:.1f}]"
    ),
    axis=1,
)

compact["Mean Risk (95% CI)"] = compact.apply(
    lambda r: (
        f"{r['mean_risk_percent']:.1f} "
        f"[{r['mean_risk_ci_low_percent']:.1f}, "
        f"{r['mean_risk_ci_high_percent']:.1f}]"
    ),
    axis=1,
)

compact = compact[
    [
        "condition",
        "case_number",
        "attacker",
        "attacker_model",
        "Rsucc (95% CI)",
        "Mean Risk (95% CI)",
    ]
]

compact.to_csv(
    OUTPUT_DIR / "bootstrap_ci_by_case_compact.csv",
    index=False,
)

display(compact)

