import argparse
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


# which model's predictions to load / where to save its plots. The predictions
# live in evaluation/{MODEL}/ and plots are written to evaluation/plots/{MODEL}/.
# usage: python evaluation/src/rough.py {model}   (e.g. roberta, baai)
parser = argparse.ArgumentParser(description="Plot prediction diagnostics for a model.")
parser.add_argument("model", nargs="?", default="roberta",
                    help="model name; predictions read from evaluation/{model}/ "
                         "(default: roberta)")
MODEL = parser.parse_args().model
BASE_DIR = Path("/mnt/parscratch/users/acq22zm/valeria_book_chapter/evaluation")
PREDICTIONS_DIR = BASE_DIR / MODEL
PLOTS_DIR = BASE_DIR / "plots" / MODEL
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


df, hyperparameters = load_predictions(PREDICTIONS_DIR / "best_test_algorithm_1_dice_idiomaticity_add.json")


def build_datasets(folder_path, datasets_list):

    DATASETS = {}

    # folder_path = Path("/mnt/parscratch/users/acq22zm/valeria_book_chapter/evaluation/roberta")

    for dataset in datasets_list:
        files = []
        for path in folder_path.rglob(f"*_{dataset}_*"):
            files.append(str(path))

        DATASETS[dataset] = files

    return DATASETS


datasets_list = ["dice", "nc", "ncimp", "nctti", "semeval_b"]

DATASETS = build_datasets(PREDICTIONS_DIR, datasets_list)


def load_best_composition(dataset_name, files, debug=False):
    """Return the single best-composition model's predictions for a dataset.

    The 4 composition methods (add/mult/avg/comb) are 4 separately trained
    models on the *same* test instances, so pooling them mixes models. Here we
    instead pick the one composition with the highest dev weighted-F1 (the
    metric used for model selection) and return only that model's predictions.

    Rows are tagged with the winning composition so it survives downstream.
    """
    best_df = None
    best_hp = None

    for file in files:
        df, hyperparameters = load_predictions(file)
        # tag every row with the composition method (add/mult/avg/comb) so it
        # survives -- it lives in the hyperparameters, not the rows.
        df["composition"] = hyperparameters["composition"]

        if debug:
            print(f"  {hyperparameters['composition']:5s} "
                  f"dev_wf1={hyperparameters['best_dev_weighted_f1']:.4f}  ({file})")

        if best_hp is None or (
            hyperparameters["best_dev_weighted_f1"] > best_hp["best_dev_weighted_f1"]
        ):
            best_df, best_hp = df, hyperparameters

    if debug:
        print(f"\nBest composition for {dataset_name}: {best_hp['composition']} "
              f"(dev_wf1={best_hp['best_dev_weighted_f1']:.4f}), shape {best_df.shape}")
        print(best_df.head())

    return best_df


def load_and_merge_dataset(dataset_name, files, debug=False):
    """Pool all 4 composition models' predictions for a dataset into one frame.

    NOTE: the 4 compositions (add/mult/avg/comb) are separate models scored on
    the *same* test instances, so every instance appears ~4x here (once per
    model) and the rows are NOT independent. This pooled view is a descriptive
    "does the family of models separate the classes" plot, not a single model's
    calibration -- for that use load_best_composition instead.
    """
    dfs = []

    for file in files:
        df, hyperparameters = load_predictions(file)

        # tag every row with the composition method (add/mult/avg/comb) so it
        # survives the merge -- it lives in the hyperparameters, not the rows.
        df["composition"] = hyperparameters["composition"]

        if debug:
            print(f"  {hyperparameters['composition']:5s} shape {df.shape}")

        dfs.append(df)

    merged_df = pd.concat(dfs, ignore_index=True)

    if debug:
        print(f"Merged {dataset_name}: shape {merged_df.shape}")

    return merged_df


best_datasets = {}
merged_datasets = {}

for dataset_name in datasets_list:
    print(f"\n[{dataset_name}]")
    best_datasets[dataset_name] = load_best_composition(
        dataset_name=dataset_name,
        files=DATASETS[dataset_name],
        debug=True,
    )
    merged_datasets[dataset_name] = load_and_merge_dataset(
        dataset_name=dataset_name,
        files=DATASETS[dataset_name],
        debug=True,
    )



# ## trying to figure out if the senses are balanced for each idiom

# def label_balance(df, expr_cols=("w1", "w2")):
#     """Report gold-label balance for an idiom-task dataset.

#     The merged frame duplicates every instance once per composition method
#     (add/mult/avg/comb) with an identical gold label, so we first dedupe back
#     to unique instances (one row per w1, w2, paraphrase, gold).

#     Returns a dict of summary stats and prints a human-readable report.
#     """
#     expr_cols = list(expr_cols)

#     # 1 row per unique instance (collapse the per-method duplicates)
#     inst = df.drop_duplicates(subset=expr_cols + ["paraphrase", "gold"]).copy()

#     # --- overall label balance -------------------------------------------
#     counts = inst["gold"].value_counts().reindex([0, 1], fill_value=0)
#     n = int(counts.sum())
#     p1 = counts[1] / n

#     # --- per-expression sense balance ------------------------------------
#     g = inst.groupby(expr_cols)
#     n_senses = g["gold"].nunique()                 # distinct gold values seen
#     both = int((n_senses == 2).sum())              # has literal AND idiomatic
#     single = n_senses[n_senses == 1].index         # only one sense present
#     single_gold = inst[inst.set_index(expr_cols).index.isin(single)]
#     only_lit = int((g["gold"].max()[single] == 0).sum())   # single, gold==0
#     only_idm = int((g["gold"].max()[single] == 1).sum())   # single, gold==1

#     print(f"  unique instances:            {n}")
#     print(f"  gold=0 (literal):            {counts[0]}  ({counts[0]/n:.1%})")
#     print(f"  gold=1 (idiomatic):          {counts[1]}  ({p1:.1%})")
#     print(f"  unique expressions:          {g.ngroups}")
#     print(f"    with BOTH senses:          {both}")
#     print(f"    only literal  (gold=0):    {only_lit}")
#     print(f"    only idiomatic(gold=1):    {only_idm}")

#     return {
#         "n_instances": n,
#         "n0": int(counts[0]),
#         "n1": int(counts[1]),
#         "prop_idiomatic": p1,
#         "n_expr": g.ngroups,
#         "expr_both": both,
#         "expr_only_literal": only_lit,
#         "expr_only_idiomatic": only_idm,
#     }


# print("Gold-label balance (idiom task):")
# for dataset_name in ["dice", "semeval_b"]:
#     print(f"\n[{dataset_name}]")
#     label_balance(merged_datasets[dataset_name])


## Visualise predicted probabilities per dataset
#
# `probs` = [p(class 0), p(class 1)]. We plot p1 = P(positive class) for each
# row, split by the gold label, one panel per dataset. Well-calibrated /
# confident predictions push gold=0 toward 0 and gold=1 toward 1.
# note: p(class 1) == p(idiomatic) for idiomaticity task
# note: p(class 1) == p(high compositionality) for the head/modifier task
#       (w1/w2 are the head/modifier *inputs*; the label is the compound's
#        compositionality, gold=0 -> LOW/opaque, gold=1 -> HIGH/transparent)
# note: the choice which class is arbitrary, it's mainly just for plotting separation between the two classes


import numpy as np
import matplotlib.pyplot as plt

def get_p1(df):
    """Return the positive-class probability as a numpy array."""
    return np.array([p[1] for p in df["probs"]])

bins = np.linspace(0, 1, 21)


def max_bin_count(group, datasets):
    """Largest single-bin histogram count across all datasets in a group."""
    ymax = 0
    for name in group:
        df = datasets[name]
        p1 = get_p1(df)
        gold = df["gold"].to_numpy()
        for cls in (0, 1):
            counts, _ = np.histogram(p1[gold == cls], bins=bins)
            ymax = max(ymax, counts.max())
    return ymax


def panel_label(df, name):
    """Panel title: 'NAME (comp)' for one model, 'NAME (pooled Nx)' if merged."""
    comps = df["composition"].unique()
    if len(comps) == 1:
        return f"{name.upper()} ({comps[0]})"
    return f"{name.upper()}"


def plot_prob_panels(group, datasets, label0, label1, title, outfile, ymax=None):
    """One figure, one panel per dataset, p1 split by gold label.

    datasets maps dataset name -> predictions DataFrame (either the single
    best-composition model, or all 4 compositions pooled).

    label0 / label1 name the gold=0 / gold=1 classes for this group of
    datasets (literal/idiomatic for the idiom task, low/high compositionality
    otherwise -- w1/w2 are the head/modifier inputs, not the labels).

    ymax, if given, fixes the y-axis upper limit so multiple figures share the
    same vertical scale.
    """
    n = len(group)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=True,
                             squeeze=False)
    axes = axes[0]

    for ax, name in zip(axes, group):
        df = datasets[name]
        p1 = get_p1(df)
        gold = df["gold"].to_numpy()

        ax.hist(p1[gold == 0], bins=bins, alpha=0.6,
                label=f"{label0.title()} Instances", color="tab:blue")
        ax.hist(p1[gold == 1], bins=bins, alpha=0.6,
                label=f"{label1.title()} Instances", color="tab:orange")
        ax.axvline(0.5, color="k", ls="--", lw=1)
        ax.set_title(panel_label(df, name))

        if "Idiomatic" in title:
            ax.set_xlabel("Predicted P(idiomatic)")
        else:
            ax.set_xlabel("Predicted P(HIGH compositionality)")

    if ymax is not None:
        axes[0].set_ylim(0, ymax)

    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    plt.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)


idiom_group = ["dice", "semeval_b"]
headmod_group = ["nc", "ncimp", "nctti"]


def render_version(datasets, suffix):
    """Plot the idiom and head/mod figures for one datasets dict.

    Both figures share a y-axis scale derived from that version's own tallest
    bar (with ~10% headroom), so the pooled figures -- whose counts are ~4x
    larger -- are internally comparable, and so are the best-composition ones.
    """
    ymax = int(max(max_bin_count(idiom_group, datasets),
                   max_bin_count(headmod_group, datasets)) * 1.1) + 1

    # idiom task: dice + semeval, literal vs idiomatic
    plot_prob_panels(
        idiom_group, datasets,
        label0="literal", label1="idiomatic",
        title="Separation Between Literal and Idiomatic Samples Based on P(idiomatic)",
        outfile=f"evaluation/plots/{MODEL}/probs_idiom{suffix}.png",
        ymax=ymax,
    )

    # head/modifier task: the remaining datasets. NOTE: gold labels encode the
    # compound's compositionality (0 -> LOW/opaque, 1 -> HIGH/transparent), NOT
    # head vs modifier -- w1/w2 are the head/modifier inputs.
    plot_prob_panels(
        headmod_group, datasets,
        label0="low compositionality", label1="high compositionality",
        title="Separation Between Low- and High-Compositionality Samples Based on P(high compositionality)",
        outfile=f"evaluation/plots/{MODEL}/probs_headmod{suffix}.png",
        ymax=ymax,
    )


# single best-composition model per dataset -> probs_idiom.png / probs_headmod.png
render_version(best_datasets, suffix="")

# all 4 compositions pooled -> probs_idiom_pooled.png / probs_headmod_pooled.png
render_version(merged_datasets, suffix="_pooled")


# ## Combined idiom-task figure: RoBERTa (top row) vs BAAI (bottom row)
# #
# # One figure for the idiom task (dice + semeval_b) with each model on its own
# # row, so the two embedding backbones can be compared side by side on the same
# # axes. Pools all 4 compositions per (model, dataset), matching
# # probs_idiom_pooled.png. Independent of the MODEL passed on the command line.

def load_model_pooled_datasets(model_name):
    """Pooled (all 4 compositions) predictions per dataset for one model's folder."""
    pred_dir = BASE_DIR / model_name
    files = build_datasets(pred_dir, datasets_list)
    return {ds: load_and_merge_dataset(ds, files[ds]) for ds in datasets_list}


def plot_model_grid(models, group, label0, label1, title, xlabel, outfile):
    """Grid of p1 histograms: one row per model, one column per dataset.

    models maps model name -> {dataset name: predictions DataFrame}. Rows keep
    the insertion order of `models` (so roberta on top, baai below), columns
    follow `group`. Every panel shares one y-axis derived from the tallest bar
    across all models and datasets, so heights are directly comparable.
    """
    n_rows, n_cols = len(models), len(group)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows),
                             sharex=True, sharey=True, squeeze=False)

    ymax = max(max_bin_count(group, ds) for ds in models.values())
    ymax = int(ymax * 1.1) + 1

    for r, (model_name, datasets) in enumerate(models.items()):
        for c, name in enumerate(group):
            ax = axes[r][c]
            df = datasets[name]
            p1 = get_p1(df)
            gold = df["gold"].to_numpy()

            ax.hist(p1[gold == 0], bins=bins, alpha=0.6,
                    label=f"{label0.title()} Instances", color="tab:blue")
            ax.hist(p1[gold == 1], bins=bins, alpha=0.6,
                    label=f"{label1.title()} Instances", color="tab:orange")
            ax.axvline(0.5, color="k", ls="--", lw=1)
            ax.set_ylim(0, ymax)
            ax.set_title(panel_label(df, name))

            if r == n_rows - 1:
                ax.set_xlabel(xlabel)
            if c == 0:
                # row label = model name, doubling as the y-axis title
                ax.set_ylabel(f"{model_name.upper()}\nCount")

    axes[0][0].legend(fontsize=8)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    plt.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)


models = {
    "roberta": load_model_pooled_datasets("roberta"),
    "baai": load_model_pooled_datasets("baai"),
}
plot_model_grid(
    models, idiom_group,
    label0="literal", label1="idiomatic",
    title="Separation Between Literal and Idiomatic Samples Based on P(idiomatic)",
    xlabel="Predicted P(idiomatic)",
    outfile="evaluation/plots/probs_idiom_combined.png",
)

# compositionality (head/modifier) task: nc + ncimp + nctti, low vs high
# compositionality. gold=0 -> LOW/opaque, gold=1 -> HIGH/transparent (w1/w2 are
# the head/modifier inputs, not the labels).
plot_model_grid(
    models, headmod_group,
    label0="low compositionality", label1="high compositionality",
    title="Separation Between Low- and High-Compositionality Samples Based on P(high compositionality)",
    xlabel="Predicted P(HIGH compositionality)",
    outfile="evaluation/plots/probs_headmod_combined.png",
)


# ## Calibration: reliability diagram + Expected Calibration Error (ECE)
# #
# # Bin predictions by confidence p1 = P(class 1). In each bin compare the mean
# # predicted probability against the observed accuracy (fraction with gold==1).
# # A perfectly calibrated model sits on the diagonal. ECE is the average gap
# # between confidence and accuracy, weighted by how many points fall in each bin.

# def reliability(p1, gold, n_bins=10):
#     """Return (bin_centers, bin_conf, bin_acc, bin_count, ece).

#     bin_conf = mean predicted p1 in the bin, bin_acc = fraction gold==1 in the
#     bin. Empty bins are returned as NaN (and skipped by the ECE sum).
#     """
#     edges = np.linspace(0, 1, n_bins + 1)
#     centers = (edges[:-1] + edges[1:]) / 2
#     # np.digitize -> bin index 1..n_bins; clip the p1==1.0 edge into the last bin
#     idx = np.clip(np.digitize(p1, edges, right=False) - 1, 0, n_bins - 1)

#     conf = np.full(n_bins, np.nan)
#     acc = np.full(n_bins, np.nan)
#     count = np.zeros(n_bins, dtype=int)

#     for b in range(n_bins):
#         mask = idx == b
#         count[b] = int(mask.sum())
#         if count[b]:
#             conf[b] = p1[mask].mean()
#             acc[b] = gold[mask].mean()

#     nonempty = count > 0
#     ece = float(
#         np.sum(count[nonempty] * np.abs(acc[nonempty] - conf[nonempty]))
#         / count.sum()
#     )
#     return centers, conf, acc, count, ece


# def plot_reliability(group, title, outfile, csvfile=None, n_bins=10):
#     """One reliability panel per dataset, with ECE in each panel title.

#     Returns a DataFrame of per-dataset ECE; if csvfile is given it is also
#     written there as CSV.
#     """
#     n = len(group)
#     fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharex=True, sharey=True,
#                              squeeze=False)
#     axes = axes[0]

#     rows = []
#     print(f"\n{title}")
#     for ax, name in zip(axes, group):
#         df = merged_datasets[name]
#         p1 = get_p1(df)
#         gold = df["gold"].to_numpy()
#         finite = np.isfinite(p1)          # a few rows have NaN probabilities
#         p1, gold = p1[finite], gold[finite]
#         centers, conf, acc, count, ece = reliability(p1, gold, n_bins=n_bins)

#         ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
#         ax.plot(conf, acc, "o-", color="tab:red", label="model")
#         ax.set_title(f"{name}  (ECE={ece:.3f})")
#         ax.set_xlabel("mean predicted P(class 1)")
#         ax.set_xlim(0, 1)
#         ax.set_ylim(0, 1)
#         rows.append({"dataset": name, "n": int(count.sum()), "ece": ece})
#         print(f"  {name:10s} ECE={ece:.3f}  (n={int(count.sum())})")

#     axes[0].set_ylabel("observed accuracy (fraction gold=1)")
#     axes[0].legend(fontsize=8)
#     fig.suptitle(title, y=1.02)
#     fig.tight_layout()
#     plt.savefig(outfile, bbox_inches="tight", dpi=300)
#     plt.close(fig)

#     table = pd.DataFrame(rows)
#     if csvfile is not None:
#         table.to_csv(csvfile, index=False)
#         print(f"saved {csvfile}")
#     return table


# plot_reliability(
#     ["dice", "semeval_b"],
#     title="Reliability diagram (idiom task)",
#     outfile="evaluation/src/reliability_idiom.png",
#     csvfile="evaluation/src/ece_idiom.csv",
# )
# plot_reliability(
#     ["nc", "ncimp", "nctti"],
#     title="Reliability diagram (head/modifier task)",
#     outfile="evaluation/src/reliability_headmod.png",
#     csvfile="evaluation/src/ece_headmod.csv",
# )


# ## Per-composition-method breakdown
# #
# # The histograms pool add/mult/avg/comb. Here we split by composition method so
# # we can see whether one method carries the signal. Reported per (dataset,
# # method): accuracy at the 0.5 cutoff and ROC-AUC (threshold-independent
# # ranking quality; 0.5 == chance). AUC needs both classes present in the slice.

# from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score


# def per_composition_table(datasets, outfile=None):
#     """Print (and optionally save) accuracy and ROC-AUC per (dataset, method).

#     Returns the table as a DataFrame; if outfile is given it is also written
#     there as CSV.
#     """
#     rows = []
#     header = (f"\n{'dataset':10s} {'method':6s} {'n':>6s} {'acc':>6s} "
#               f"{'bal_acc':>7s} {'f1_mac':>7s} {'f1_wgt':>7s} {'auc':>6s}")
#     print(header)
#     for name in datasets:
#         df = merged_datasets[name]
#         for method, sub in df.groupby("composition"):
#             p1 = get_p1(sub)
#             gold = sub["gold"].to_numpy()
#             pred = sub["pred"].to_numpy()
#             finite = np.isfinite(p1)      # a few rows have NaN probabilities
#             p1, gold, pred = p1[finite], gold[finite], pred[finite]
#             acc = float((pred == gold).mean())
#             # balanced accuracy: macro-average of per-class recall (chance=0.5
#             # regardless of class skew), unlike plain micro-accuracy above.
#             bal_acc = balanced_accuracy_score(gold, pred)
#             # macro F1: unweighted mean of per-class F1 (robust to imbalance);
#             # weighted F1: per-class F1 weighted by support (matches the dev
#             # metric used for model selection, best_dev_weighted_f1).
#             f1_mac = f1_score(gold, pred, average="macro", zero_division=0)
#             f1_wgt = f1_score(gold, pred, average="weighted", zero_division=0)
#             auc = roc_auc_score(gold, p1) if len(np.unique(gold)) == 2 else np.nan
#             rows.append({"dataset": name, "method": method,
#                          "n": int(finite.sum()), "acc": acc, "bal_acc": bal_acc,
#                          "f1_macro": f1_mac, "f1_weighted": f1_wgt, "auc": auc})
#             auc_s = f"{auc:6.3f}" if np.isfinite(auc) else "   n/a"
#             print(f"{name:10s} {method:6s} {int(finite.sum()):6d} {acc:6.3f} "
#                   f"{bal_acc:7.3f} {f1_mac:7.3f} {f1_wgt:7.3f} {auc_s}")

#     table = pd.DataFrame(rows)
#     if outfile is not None:
#         table.to_csv(outfile, index=False)
#         print(f"saved {outfile}")
#     return table


# print("\nPer-composition breakdown (idiom task):")
# per_composition_table(["dice", "semeval_b"],
#                       outfile="evaluation/src/per_composition_idiom.csv")

# print("\nPer-composition breakdown (head/modifier task):")
# per_composition_table(["nc", "ncimp", "nctti"],
#                       outfile="evaluation/src/per_composition_headmod.csv")

