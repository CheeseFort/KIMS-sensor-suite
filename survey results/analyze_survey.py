#!/usr/bin/env python3
"""KIMS survey analysis using participant-cluster bootstrap.

Plots and tests use identical group-level metrics. Each bootstrap replicate
resamples participants and keeps all of each selected participant's trials.
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED = [
    "Participant ID", "Scene ID", "Stage", "Image Type", "Actual People",
    "Reported People", "Confidence",
]
STAGES = ["normal", "timed"]
IMAGE_TYPES = ["fusion_01", "ir", "rgb"]
METRICS = [
    "Precision", "Recall", "Exact Match Accuracy",
    "Mean Absolute Error", "Signed Count Error", "Mean Confidence",
]
STAT_COLS = [
    "n", "tp", "fp", "fn", "exact", "abs_error",
    "signed_error", "confidence_sum", "confidence_n",
]


def arguments():
    parser = argparse.ArgumentParser(
        description="Analyze survey responses with participant-cluster bootstrap."
    )
    parser.add_argument("csv_file", nargs="?", default="responses.csv")
    parser.add_argument("--output-dir", default="analysis_results")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence-threshold", type=float, default=2)
    return parser.parse_args()


def load_data(path):
    if not path.is_file():
        sys.exit(f"ERROR: response CSV not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit("ERROR: missing required columns: " + ", ".join(missing))

    df = df.copy()
    df["Participant ID"] = df["Participant ID"].astype("string").str.strip()
    df["Scene ID"] = df["Scene ID"].astype("string").str.strip()
    df["Stage"] = df["Stage"].astype("string").str.strip().str.lower()
    df["Image Type"] = df["Image Type"].astype("string").str.strip().str.lower()
    for col in ["Actual People", "Reported People", "Confidence"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)

    if df.empty:
        sys.exit("ERROR: no complete response rows remain.")
    if not set(df["Stage"]).issubset(STAGES):
        sys.exit(f"ERROR: unexpected Stage values: {sorted(set(df['Stage']) - set(STAGES))}")
    if not set(df["Image Type"]).issubset(IMAGE_TYPES):
        sys.exit(
            f"ERROR: unexpected Image Type values: "
            f"{sorted(set(df['Image Type']) - set(IMAGE_TYPES))}"
        )
    for col in ["Actual People", "Reported People"]:
        if (df[col] < 0).any() or not np.allclose(df[col], np.round(df[col])):
            sys.exit(f"ERROR: {col} must contain non-negative whole numbers.")
    if not df["Confidence"].between(1, 5).all():
        sys.exit("ERROR: Confidence must be between 1 and 5.")
    if "Trial" in df.columns and df.duplicated(
        ["Participant ID", "Trial"]
    ).any():
        sys.exit("ERROR: duplicate Participant ID + Trial rows found.")
    return df


def participant_scene_array(df, participants, scenes):
    """Build participant x scene x group x sufficient-statistic array."""
    work = df.copy()
    actual = work["Actual People"].to_numpy(float)
    reported = work["Reported People"].to_numpy(float)
    work["n"] = 1.0
    work["tp"] = np.minimum(actual, reported)
    work["fp"] = np.maximum(reported - actual, 0)
    work["fn"] = np.maximum(actual - reported, 0)
    work["exact"] = (actual == reported).astype(float)
    work["abs_error"] = np.abs(reported - actual)
    work["signed_error"] = reported - actual
    work["confidence_sum"] = work["Confidence"].to_numpy(float)
    work["confidence_n"] = 1.0

    groups = [(s, t) for s in STAGES for t in IMAGE_TYPES]
    p_index = {p: i for i, p in enumerate(participants)}
    scene_index = {scene: i for i, scene in enumerate(scenes)}
    g_index = {g: i for i, g in enumerate(groups)}
    arr = np.zeros(
        (len(participants), len(scenes), len(groups), len(STAT_COLS)),
        dtype=float,
    )
    grouped = work.groupby(
        ["Participant ID", "Scene ID", "Stage", "Image Type"],
        observed=True,
    )[STAT_COLS].sum()
    for (participant, scene, stage, image_type), values in grouped.iterrows():
        arr[
            p_index[str(participant)],
            scene_index[str(scene)],
            g_index[(str(stage), str(image_type))],
            :
        ] = values.to_numpy(float)

    counts = {
        f"{stage}|{image_type}": int(
            ((df["Stage"] == stage) & (df["Image Type"] == image_type)).sum()
        )
        for stage, image_type in groups
    }
    return arr, groups, counts


def metrics_from_sums(sums):
    n, tp, fp, fn, exact, abs_err, signed_err, conf_sum, conf_n = np.moveaxis(
        sums, -1, 0
    )
    pden, rden = tp + fp, tp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([
            np.divide(tp, pden, out=np.full_like(tp, np.nan), where=pden > 0),
            np.divide(tp, rden, out=np.full_like(tp, np.nan), where=rden > 0),
            np.divide(exact, n, out=np.full_like(n, np.nan), where=n > 0),
            np.divide(abs_err, n, out=np.full_like(n, np.nan), where=n > 0),
            np.divide(signed_err, n, out=np.full_like(n, np.nan), where=n > 0),
            np.divide(conf_sum, conf_n, out=np.full_like(conf_n, np.nan), where=conf_n > 0),
        ], axis=-1)


def holm(p_values):
    result = [np.nan] * len(p_values)
    valid = sorted(
        [(i, p) for i, p in enumerate(p_values) if np.isfinite(p)],
        key=lambda x: x[1],
    )
    running = 0.0
    m = len(valid)
    for rank, (index, p) in enumerate(valid):
        running = max(running, min(1.0, (m - rank) * p))
        result[index] = running
    return result


def comparisons(groups):
    out = []
    for stage in STAGES:
        for a, b in itertools.combinations(IMAGE_TYPES, 2):
            out.append((f"{stage}: {a} vs {b}", (stage, a), (stage, b)))
    for image_type in IMAGE_TYPES:
        out.append((
            f"{image_type}: normal vs timed",
            ("normal", image_type), ("timed", image_type),
        ))
    return out

def make_plot(summary, label, output_dir):
    scale = 2
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))
    x = np.arange(len(STAGES))
    width = 0.24
    offsets = np.linspace(-width, width, len(IMAGE_TYPES))
    for mi, metric in enumerate(METRICS):
        ax = axes.flat[mi]
        for ti, image_type in enumerate(IMAGE_TYPES):
            subset = summary[summary["Image Type"] == image_type].set_index(
                "Stage"
            ).reindex(STAGES)
            estimate = subset[metric].to_numpy(float)
            low = subset[f"{metric} CI Low"].to_numpy(float)
            high = subset[f"{metric} CI High"].to_numpy(float)
            yerr = np.vstack([
                np.maximum(estimate - low, 0),
                np.maximum(high - estimate, 0),
            ])
            yerr[:, ~np.isfinite(estimate)] = 0
            ax.bar(
                x + offsets[ti], estimate, width, yerr=yerr,
                capsize=3 * scale, label=image_type,
            )
        ax.set_title(metric, fontsize=12 * scale)
        ax.set_xticks(x, STAGES, fontsize=10 * scale)
        ax.set_xlabel("Trial stage", fontsize=10 * scale)
        ax.set_ylabel(metric, fontsize=10 * scale)
        ax.tick_params(axis="both", labelsize=10 * scale)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        if metric in ["Precision", "Recall", "Exact Match Accuracy"]:
            ax.set_ylim(0, 1)
        if mi == 0:
            ax.legend(
                title="Image type",
                fontsize=9 * scale,
                title_fontsize=10 * scale,
            )
    fig.suptitle(
        f"Survey metrics — {label}",
        fontsize=15 * scale,
        fontweight="bold",
    )
    fig.tight_layout()
    suffix = label.lower().replace(" ", "_").replace(">", "gt")
    fig.savefig(
        output_dir / f"metrics_{suffix}.pdf",
        format="pdf",
        dpi=200,
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close(fig)


def analyze(df, label, output_dir, reps, rng):
    participants = sorted(df["Participant ID"].astype(str).unique())
    scenes = sorted(df["Scene ID"].astype(str).unique())
    if len(participants) < 2 or len(scenes) < 2:
        raise ValueError(f"{label}: at least two participants and two scenes are required.")
    arr, groups, counts = participant_scene_array(df, participants, scenes)
    point = metrics_from_sums(arr.sum(axis=(0, 1)))

    # Two-way (pigeonhole) cluster bootstrap: resample participants and
    # scenes independently. This preserves repeated trials within each
    # participant and shared scene effects across participants.
    boot = np.full((reps, len(groups), len(METRICS)), np.nan)
    for r in range(reps):
        p_draw = rng.integers(0, len(participants), size=len(participants))
        s_draw = rng.integers(0, len(scenes), size=len(scenes))
        p_weights = np.bincount(p_draw, minlength=len(participants))
        s_weights = np.bincount(s_draw, minlength=len(scenes))
        sampled_sums = np.einsum("p,s,psgd->gd", p_weights, s_weights, arr)
        boot[r] = metrics_from_sums(sampled_sums)

    summary_rows = []
    for gi, (stage, image_type) in enumerate(groups):
        mask = (df["Stage"] == stage) & (df["Image Type"] == image_type)
        row = {
            "Analysis": label,
            "Stage": stage,
            "Image Type": image_type,
            "Responses": counts[f"{stage}|{image_type}"],
            "Participants": int(df.loc[mask, "Participant ID"].nunique()),
        }
        for mi, metric in enumerate(METRICS):
            sample = boot[:, gi, mi]
            sample = sample[np.isfinite(sample)]
            row[metric] = point[gi, mi]
            row[f"{metric} CI Low"] = (
                np.percentile(sample, 2.5) if len(sample) else np.nan
            )
            row[f"{metric} CI High"] = (
                np.percentile(sample, 97.5) if len(sample) else np.nan
            )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    test_rows = []
    for mi, metric in enumerate(METRICS):
        metric_rows = []
        for name, first, second in comparisons(groups):
            i, j = groups.index(first), groups.index(second)
            a, b = point[i, mi], point[j, mi]
            difference = a - b
            delta = boot[:, i, mi] - boot[:, j, mi]
            delta = delta[np.isfinite(delta)]
            if not np.isfinite(difference) or len(delta) < max(100, reps // 2):
                lo = hi = p = np.nan
            else:
                lo, hi = np.percentile(delta, [2.5, 97.5])
                centered = delta - difference
                p = (
                    1 + np.count_nonzero(np.abs(centered) >= abs(difference))
                ) / (len(centered) + 1)
            metric_rows.append({
                "Analysis": label,
                "Metric": metric,
                "Comparison": name,
                "First Estimate": a,
                "Second Estimate": b,
                "Difference (first - second)": difference,
                "Difference CI Low": lo,
                "Difference CI High": hi,
                "p-value": p,
            })
        adjusted = holm([r["p-value"] for r in metric_rows])
        for row, adj in zip(metric_rows, adjusted):
            row["Holm-adjusted p-value"] = adj
            row["Significant (adjusted, 0.05)"] = bool(
                adj < 0.05
            ) if np.isfinite(adj) else False
            test_rows.append(row)

    tests = pd.DataFrame(test_rows)
    make_plot(summary, label, output_dir)
    return summary, tests


def main():
    args = arguments()
    if args.bootstrap < 1000:
        sys.exit("ERROR: use at least 1000 bootstrap replicates.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(Path(args.csv_file))

    print(f"Loaded {len(df)} responses from {args.csv_file}.")
    print(f"Participants: {df['Participant ID'].nunique()}")
    print("\nResponses by stage and image type:")
    print(df.groupby(["Stage", "Image Type"]).size().unstack(fill_value=0))

    rng = np.random.default_rng(args.seed)
    summary_all, tests_all = analyze(
        df, "All responses", output_dir, args.bootstrap, rng
    )

    filtered = df[df["Confidence"] > args.confidence_threshold].copy()
    summaries = [summary_all]
    tests = [tests_all]
    if not filtered.empty and filtered["Participant ID"].nunique() >= 2:
        summary_f, tests_f = analyze(
            filtered,
            f"Confidence > {args.confidence_threshold:g}",
            output_dir,
            args.bootstrap,
            rng,
        )
        summaries.append(summary_f)
        tests.append(tests_f)
    else:
        print("\nWARNING: not enough participants remain for filtered analysis.")

    summary = pd.concat(summaries, ignore_index=True)
    test_table = pd.concat(tests, ignore_index=True)
    summary.to_csv(output_dir / "metric_summary.csv", index=False)
    test_table.to_csv(output_dir / "statistical_tests.csv", index=False)

    print("\nMetric summary:")
    print(summary[
        ["Analysis", "Stage", "Image Type", "Responses", "Participants", *METRICS]
    ].to_string(index=False))
    print("\nTests (Holm-adjusted p-values):")
    print(test_table[
        ["Analysis", "Metric", "Comparison", "Difference (first - second)",
         "Difference CI Low", "Difference CI High", "p-value",
         "Holm-adjusted p-value", "Significant (adjusted, 0.05)"]
    ].to_string(index=False))

    print(f"\nFiles saved in: {output_dir.resolve()}")
    print(
        "\nMetric notes:\n"
        "* TP = sum(min(actual count, reported count)); FP and FN are count errors.\n"
        "* Precision = TP/(TP+FP); recall = TP/(TP+FN).\n"
        "* Zero-denominator precision/recall is undefined (blank/NaN), not zero.\n"
        "* Signed count error = reported minus actual; positive means overcounting.\n"
        "* Two-way bootstrap resamples participants and scenes independently.\n"
        "* Holm correction is applied across the comparisons for each metric.\n"
        "* Confidence-filtered results are secondary and may be selection-biased."
    )


if __name__ == "__main__":
    main()
