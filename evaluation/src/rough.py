import pandas as pd
from tqdm import tqdm
import os
from pathlib import Path
import json


def load_predictions(path):
    """Load a predictions JSON file into a DataFrame (one row per prediction).

    Returns (df, hyperparameters), where df has columns w1, w2, paraphrase,
    gold, pred, probs.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No JSON file at {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data["predictions"])
    return df, data["hyperparameters"]


df, hyperparameters = load_predictions("/mnt/parscratch/users/acq22zm/valeria_book_chapter/evaluation/retrained_test_predictions/best_test_algorithm_1_dice_idiomaticity_add.json")


def build_datasets(folder_path, datasets_list):

    DATASETS = {}

    # folder_path = Path("/mnt/parscratch/users/acq22zm/valeria_book_chapter/evaluation/retrained_test_predictions")

    for dataset in datasets_list:
        files = []
        for path in folder_path.rglob(f"*_{dataset}_*"):
            files.append(str(path))

        DATASETS[dataset] = files

    return DATASETS


datasets_list = ["dice", "nc", "ncimp", "nctti", "semeval_b"]

DATASETS = build_datasets(
    Path("/mnt/parscratch/users/acq22zm/valeria_book_chapter/evaluation/retrained_test_predictions"),
    datasets_list)


def load_and_merge_dataset(dataset_name, files, debug=False):
    dfs = []

    for file in files:
        df, hyperparameters = load_predictions(file)

        # tag every row with the composition method (add/mult/avg/comb) so it
        # survives the merge -- it lives in the hyperparameters, not the rows.
        df["composition"] = hyperparameters["composition"]

        if debug:
            print(f"\nFile: {file}")
            print(f"Shape: {df.shape}")

        dfs.append(df)

    merged_df = pd.concat(dfs, ignore_index=True)

    if debug:
        print(f"\nMerged dataset: {dataset_name}")
        print(f"Merged shape: {merged_df.shape}")
        print(merged_df.head())

    return merged_df


def lenient_consistency(df):
    pass


def strict_consistency(df, expr_cols=("w1", "w2")):
    """Strict consistency: an expression passes only if every instance of every
    sense is predicted correctly.

    An expression (e.g. ("banana", "republic")) groups all its rows — both
    senses (literal/idiomatic) and every instance of each sense (one per
    composition method). It is strictly consistent only when pred == gold for
    all of those rows.

    Returns (score, per_expr), where score is the fraction of expressions that
    are strictly consistent and per_expr is a DataFrame with one row per
    expression and a boolean `strict` column.
    """
    expr_cols = list(expr_cols)

    work = df.copy()
    work["correct"] = work["pred"] == work["gold"]

    per_expr = (
        work.groupby(expr_cols)["correct"]
        .all()
        .rename("strict")
        .reset_index()
    )
    score = per_expr["strict"].mean()
    return score, per_expr


merged_datasets = {}

for dataset_name in datasets_list:
    merged_datasets[dataset_name] = load_and_merge_dataset(
        dataset_name=dataset_name,
        files=DATASETS[dataset_name],
        debug=True,
    )

print("\nStrict consistency by dataset (idiom task):")
for dataset_name in ["dice", "semeval_b"]:
    df = merged_datasets[dataset_name]
    score, per_expr = strict_consistency(df)
    n_expr = len(per_expr)
    n_pass = int(per_expr["strict"].sum())
    print(f"  {dataset_name:10s} {score:.3f}  ({n_pass}/{n_expr} expressions)")


print("\nStrict consistency by dataset (head/mod task):")
for dataset_name in ["nc", "ncimp", "nctti"]:
    df = merged_datasets[dataset_name]
    score, per_expr = strict_consistency(df)
    n_expr = len(per_expr)
    n_pass = int(per_expr["strict"].sum())
    print(f"  {dataset_name:10s} {score:.3f}  ({n_pass}/{n_expr} expressions)")


## trying to figure out if the senses are balanced for each idiom

def label_balance(df, expr_cols=("w1", "w2")):
    """Report gold-label balance for an idiom-task dataset.

    The merged frame duplicates every instance once per composition method
    (add/mult/avg/comb) with an identical gold label, so we first dedupe back
    to unique instances (one row per w1, w2, paraphrase, gold).

    Returns a dict of summary stats and prints a human-readable report.
    """
    expr_cols = list(expr_cols)

    # 1 row per unique instance (collapse the per-method duplicates)
    inst = df.drop_duplicates(subset=expr_cols + ["paraphrase", "gold"]).copy()

    # --- overall label balance -------------------------------------------
    counts = inst["gold"].value_counts().reindex([0, 1], fill_value=0)
    n = int(counts.sum())
    p1 = counts[1] / n

    # --- per-expression sense balance ------------------------------------
    g = inst.groupby(expr_cols)
    n_senses = g["gold"].nunique()                 # distinct gold values seen
    both = int((n_senses == 2).sum())              # has literal AND idiomatic
    single = n_senses[n_senses == 1].index         # only one sense present
    single_gold = inst[inst.set_index(expr_cols).index.isin(single)]
    only_lit = int((g["gold"].max()[single] == 0).sum())   # single, gold==0
    only_idm = int((g["gold"].max()[single] == 1).sum())   # single, gold==1

    print(f"  unique instances:            {n}")
    print(f"  gold=0 (literal):            {counts[0]}  ({counts[0]/n:.1%})")
    print(f"  gold=1 (idiomatic):          {counts[1]}  ({p1:.1%})")
    print(f"  unique expressions:          {g.ngroups}")
    print(f"    with BOTH senses:          {both}")
    print(f"    only literal  (gold=0):    {only_lit}")
    print(f"    only idiomatic(gold=1):    {only_idm}")

    return {
        "n_instances": n,
        "n0": int(counts[0]),
        "n1": int(counts[1]),
        "prop_idiomatic": p1,
        "n_expr": g.ngroups,
        "expr_both": both,
        "expr_only_literal": only_lit,
        "expr_only_idiomatic": only_idm,
    }


print("Gold-label balance (idiom task):")
for dataset_name in ["dice", "semeval_b"]:
    print(f"\n[{dataset_name}]")
    label_balance(merged_datasets[dataset_name])


## Visualise predicted probabilities per dataset
#
# `probs` = [p(class 0), p(class 1)]. We plot p1 = P(positive class) for each
# row, split by the gold label, one panel per dataset. Well-calibrated /
# confident predictions push gold=0 toward 0 and gold=1 toward 1.

import numpy as np
import matplotlib.pyplot as plt

def get_p1(df):
    """Return the positive-class probability as a numpy array."""
    return np.array([p[1] for p in df["probs"]])

bins = np.linspace(0, 1, 21)


def plot_prob_panels(group, label0, label1, title, outfile):
    """One figure, one panel per dataset, p1 split by gold label.

    label0 / label1 name the gold=0 / gold=1 classes for this group of
    datasets (literal/idiomatic for the idiom task, head/modifier otherwise).
    """
    n = len(group)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=True,
                             squeeze=False)
    axes = axes[0]

    for ax, name in zip(axes, group):
        df = merged_datasets[name]
        p1 = get_p1(df)
        gold = df["gold"].to_numpy()

        ax.hist(p1[gold == 0], bins=bins, alpha=0.6,
                label=f"gold=0 ({label0})", color="tab:blue")
        ax.hist(p1[gold == 1], bins=bins, alpha=0.6,
                label=f"gold=1 ({label1})", color="tab:orange")
        ax.axvline(0.5, color="k", ls="--", lw=1)
        ax.set_title(name)
        ax.set_xlabel("P(class 1)")

    axes[0].set_ylabel("count")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    plt.savefig(outfile, bbox_inches="tight")
    plt.close(fig)


# idiom task: dice + semeval, literal vs idiomatic
plot_prob_panels(
    ["dice", "semeval_b"],
    label0="literal", label1="idiomatic",
    title="Predicted probability of positive class, by gold label (idiom task)",
    outfile="evaluation/src/probs_idiom.png",
)

# head/modifier task: the remaining datasets
plot_prob_panels(
    ["nc", "ncimp", "nctti"],
    label0="head", label1="modifier",
    title="Predicted probability of positive class, by gold label (head/modifier task)",
    outfile="evaluation/src/probs_headmod.png",
)


## Calibration: reliability diagram + Expected Calibration Error (ECE)
#
# Bin predictions by confidence p1 = P(class 1). In each bin compare the mean
# predicted probability against the observed accuracy (fraction with gold==1).
# A perfectly calibrated model sits on the diagonal. ECE is the average gap
# between confidence and accuracy, weighted by how many points fall in each bin.

def reliability(p1, gold, n_bins=10):
    """Return (bin_centers, bin_conf, bin_acc, bin_count, ece).

    bin_conf = mean predicted p1 in the bin, bin_acc = fraction gold==1 in the
    bin. Empty bins are returned as NaN (and skipped by the ECE sum).
    """
    edges = np.linspace(0, 1, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    # np.digitize -> bin index 1..n_bins; clip the p1==1.0 edge into the last bin
    idx = np.clip(np.digitize(p1, edges, right=False) - 1, 0, n_bins - 1)

    conf = np.full(n_bins, np.nan)
    acc = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        mask = idx == b
        count[b] = int(mask.sum())
        if count[b]:
            conf[b] = p1[mask].mean()
            acc[b] = gold[mask].mean()

    nonempty = count > 0
    ece = float(
        np.sum(count[nonempty] * np.abs(acc[nonempty] - conf[nonempty]))
        / count.sum()
    )
    return centers, conf, acc, count, ece


def plot_reliability(group, title, outfile, csvfile=None, n_bins=10):
    """One reliability panel per dataset, with ECE in each panel title.

    Returns a DataFrame of per-dataset ECE; if csvfile is given it is also
    written there as CSV.
    """
    n = len(group)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]

    rows = []
    print(f"\n{title}")
    for ax, name in zip(axes, group):
        df = merged_datasets[name]
        p1 = get_p1(df)
        gold = df["gold"].to_numpy()
        finite = np.isfinite(p1)          # a few rows have NaN probabilities
        p1, gold = p1[finite], gold[finite]
        centers, conf, acc, count, ece = reliability(p1, gold, n_bins=n_bins)

        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        ax.plot(conf, acc, "o-", color="tab:red", label="model")
        ax.set_title(f"{name}  (ECE={ece:.3f})")
        ax.set_xlabel("mean predicted P(class 1)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        rows.append({"dataset": name, "n": int(count.sum()), "ece": ece})
        print(f"  {name:10s} ECE={ece:.3f}  (n={int(count.sum())})")

    axes[0].set_ylabel("observed accuracy (fraction gold=1)")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    plt.savefig(outfile, bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame(rows)
    if csvfile is not None:
        table.to_csv(csvfile, index=False)
        print(f"saved {csvfile}")
    return table


plot_reliability(
    ["dice", "semeval_b"],
    title="Reliability diagram (idiom task)",
    outfile="evaluation/src/reliability_idiom.png",
    csvfile="evaluation/src/ece_idiom.csv",
)
plot_reliability(
    ["nc", "ncimp", "nctti"],
    title="Reliability diagram (head/modifier task)",
    outfile="evaluation/src/reliability_headmod.png",
    csvfile="evaluation/src/ece_headmod.csv",
)


## Per-composition-method breakdown
#
# The histograms pool add/mult/avg/comb. Here we split by composition method so
# we can see whether one method carries the signal. Reported per (dataset,
# method): accuracy at the 0.5 cutoff and ROC-AUC (threshold-independent
# ranking quality; 0.5 == chance). AUC needs both classes present in the slice.

from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score


def per_composition_table(datasets, outfile=None):
    """Print (and optionally save) accuracy and ROC-AUC per (dataset, method).

    Returns the table as a DataFrame; if outfile is given it is also written
    there as CSV.
    """
    rows = []
    header = (f"\n{'dataset':10s} {'method':6s} {'n':>6s} {'acc':>6s} "
              f"{'bal_acc':>7s} {'f1_mac':>7s} {'f1_wgt':>7s} {'auc':>6s}")
    print(header)
    for name in datasets:
        df = merged_datasets[name]
        for method, sub in df.groupby("composition"):
            p1 = get_p1(sub)
            gold = sub["gold"].to_numpy()
            pred = sub["pred"].to_numpy()
            finite = np.isfinite(p1)      # a few rows have NaN probabilities
            p1, gold, pred = p1[finite], gold[finite], pred[finite]
            acc = float((pred == gold).mean())
            # balanced accuracy: macro-average of per-class recall (chance=0.5
            # regardless of class skew), unlike plain micro-accuracy above.
            bal_acc = balanced_accuracy_score(gold, pred)
            # macro F1: unweighted mean of per-class F1 (robust to imbalance);
            # weighted F1: per-class F1 weighted by support (matches the dev
            # metric used for model selection, best_dev_weighted_f1).
            f1_mac = f1_score(gold, pred, average="macro", zero_division=0)
            f1_wgt = f1_score(gold, pred, average="weighted", zero_division=0)
            auc = roc_auc_score(gold, p1) if len(np.unique(gold)) == 2 else np.nan
            rows.append({"dataset": name, "method": method,
                         "n": int(finite.sum()), "acc": acc, "bal_acc": bal_acc,
                         "f1_macro": f1_mac, "f1_weighted": f1_wgt, "auc": auc})
            auc_s = f"{auc:6.3f}" if np.isfinite(auc) else "   n/a"
            print(f"{name:10s} {method:6s} {int(finite.sum()):6d} {acc:6.3f} "
                  f"{bal_acc:7.3f} {f1_mac:7.3f} {f1_wgt:7.3f} {auc_s}")

    table = pd.DataFrame(rows)
    if outfile is not None:
        table.to_csv(outfile, index=False)
        print(f"saved {outfile}")
    return table


print("\nPer-composition breakdown (idiom task):")
per_composition_table(["dice", "semeval_b"],
                      outfile="evaluation/src/per_composition_idiom.csv")

print("\nPer-composition breakdown (head/modifier task):")
per_composition_table(["nc", "ncimp", "nctti"],
                      outfile="evaluation/src/per_composition_headmod.csv")

