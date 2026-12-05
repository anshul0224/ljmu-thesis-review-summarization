"""
eda_extended.py - extended exploratory data analysis (Chapter 4)

What it does
    Reads the cleaned review dataset and the semantic-grouping files and writes
    extra EDA charts (PNG, 300 dpi) and tables (CSV) for Chapter 4:
      E1  review-length histogram
      E2  review length by rating (box plot) + Kruskal-Wallis test
      E3  length category (short / medium / long) by rating + chi-square test
      E4  most frequent bigrams in 1-star vs 5-star reviews (+ tables for all ratings)
      E5  threshold sensitivity from the 500-review pilot (threshold_group_comparison.csv)
      E6  rating composition of the semantic groups (how many groups mix ratings)
      E7  average within-group similarity of the 300 experimental groups
      E8  input length (words per group) by group size

How to run
    1. Copy this file into the folder that holds your CSV files
       (C:\\Users\\Anshul\\Desktop\\dataset).
    2. Open a terminal in that folder and run:
           python eda_extended.py
    3. Results are written to the "eda_outputs" folder. All key numbers are also
       collected in eda_outputs\\eda_report.txt.

    Optional: python eda_extended.py --data-dir "D:\\other\\folder" --out-dir "D:\\results"

Needs: pandas, numpy, matplotlib, scipy, scikit-learn (all already used in this project).
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

try:  # never crash on a Windows console that cannot print a character
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATASET_FILE = "amazon_reviews_multi_en_train_cleaned.csv"
THRESHOLD_FILE = "threshold_group_comparison.csv"
SELECTED_GROUPS_FILE = "selected_300_groups.csv"
ALL_GROUPS_FILE = "semantic_groups_10000.csv"

SHORT_MAX, MEDIUM_MAX = 20, 50       # same cut-offs as eda.py
HIST_MAX_WORDS = 200                  # histogram x-axis limit
TOP_N_TABLE, TOP_N_CHART = 15, 10
MIN_DF = 20                           # a term must appear in >= 20 reviews
SELECTED_THRESHOLD = 0.60

# Chart style (same look as the thesis figures)
BLUE = "#257de0"
BLUE_LIGHT, BLUE_DARK, BLUE_DARKEST = "#b6d5f8", "#1b64be", "#0e3d7e"
ORDINAL_3 = ["#84b9f3", "#257de0", "#0f4a96"]     # short -> medium -> long
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11,
    "axes.edgecolor": AXIS, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
})
THOUSANDS = FuncFormatter(lambda v, _: f"{int(v):,}")

REPORT = []


def log(line=""):
    print(line)
    REPORT.append(line)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def save_table(df, out_dir, name):
    path = out_dir / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"  table  -> {path.name}")


def save_fig(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    log(f"  figure -> {path.name}")


def styled_boxplot(ax, data, tick_labels):
    bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True,
                    medianprops=dict(color=BLUE_DARKEST, linewidth=2),
                    boxprops=dict(facecolor=BLUE_LIGHT, edgecolor=BLUE_DARK, linewidth=1.2),
                    whiskerprops=dict(color=BLUE_DARK, linewidth=1.2),
                    capprops=dict(color=BLUE_DARK, linewidth=1.2))
    ax.set_xticks(range(1, len(tick_labels) + 1))
    ax.set_xticklabels(tick_labels)
    ax.tick_params(axis="x", length=0)
    for i, values in enumerate(data, start=1):
        med = float(np.median(values))
        ax.annotate(f"{med:g}", (i + 0.27, med), xytext=(2, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color=TEXT)
    return bp


def split_field(value):
    return [part.strip() for part in str(value).split("||") if part.strip()]


# ---------------------------------------------------------------------------
# 1. Dataset: review length
# ---------------------------------------------------------------------------
def length_analysis(df, out_dir):
    log("\n" + "=" * 70)
    log("REVIEW LENGTH")
    log("=" * 70)
    wc = df["word_count"]

    # Table E1: length by rating
    rows = []
    for rating, g in df.groupby("rating"):
        w = g["word_count"]
        rows.append({"rating": f"{rating}-star", "reviews": len(w), "mean": round(w.mean(), 2),
                     "sd": round(w.std(), 2), "median": w.median(), "q1": w.quantile(0.25),
                     "q3": w.quantile(0.75), "iqr": w.quantile(0.75) - w.quantile(0.25),
                     "max": w.max(), "pct_over_100_words": round((w > 100).mean() * 100, 2)})
    rows.append({"rating": "All", "reviews": len(wc), "mean": round(wc.mean(), 2), "sd": round(wc.std(), 2),
                 "median": wc.median(), "q1": wc.quantile(0.25), "q3": wc.quantile(0.75),
                 "iqr": wc.quantile(0.75) - wc.quantile(0.25), "max": wc.max(),
                 "pct_over_100_words": round((wc > 100).mean() * 100, 2)})
    t1 = pd.DataFrame(rows)
    log(t1.to_string(index=False))
    save_table(t1, out_dir, "table_E1_length_by_rating.csv")

    # Kruskal-Wallis: does review length differ by rating?
    groups = [g["word_count"].values for _, g in df.groupby("rating")]
    h, p = stats.kruskal(*groups)
    k, n = len(groups), len(df)
    eps2 = (h - k + 1) / (n - k)
    log(f"\n  Kruskal-Wallis (word count ~ rating): H = {h:.2f}, df = {k - 1}, {fmt_p(p)}, "
        f"epsilon^2 = {eps2:.4f}")
    log("  (epsilon^2 guide: ~0.01 small, ~0.06 medium, ~0.14 large)")

    # Figure E1: histogram
    over = int((wc > HIST_MAX_WORDS).sum())
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.hist(wc[wc <= HIST_MAX_WORDS], bins=np.arange(0, HIST_MAX_WORDS + 5, 5),
            color=BLUE, edgecolor="white", linewidth=0.6)
    med, mean = wc.median(), wc.mean()
    peak = max(bar.get_height() for bar in ax.patches)
    ax.set_ylim(0, peak * 1.2)                      # head-room so labels sit above the bars
    for x, label, ha, dx in [(med, f"Median = {med:g}", "right", -4), (mean, f"Mean = {mean:.1f}", "left", 4)]:
        ax.axvline(x, color=TEXT, linestyle="--", linewidth=1)
        ax.annotate(label, (x, peak * 1.1), xytext=(dx, 0), textcoords="offset points",
                    ha=ha, va="center", fontsize=9.5, color=TEXT)
    ax.annotate(f"{over:,} reviews over {HIST_MAX_WORDS} words not shown", (1, 0.6),
                xycoords="axes fraction", ha="right", va="top", fontsize=9, color=MUTED)
    ax.set_xlabel("Review length (words)")
    ax.set_ylabel("Number of reviews")
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_xlim(0, HIST_MAX_WORDS)
    save_fig(fig, out_dir, "fig_E1_review_length_histogram.png")
    log(f"  Reviews > {HIST_MAX_WORDS} words: {over:,} ({over / len(wc) * 100:.2f}%)")

    # Figure E2: box plot by rating
    ratings = sorted(df["rating"].unique())
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    styled_boxplot(ax, [df.loc[df["rating"] == r, "word_count"].values for r in ratings],
                   [f"{r}-star" for r in ratings])
    ax.set_ylabel("Review length (words)")
    save_fig(fig, out_dir, "fig_E2_length_by_rating_boxplot.png")
    log("  (box = Q1 to Q3, line = median, whiskers = 1.5 x IQR; outliers not drawn)")

    # Table / Figure E3: length category by rating
    cat = pd.cut(df["word_count"], bins=[0, SHORT_MAX, MEDIUM_MAX, np.inf],
                 labels=[f"Short (<= {SHORT_MAX})", f"Medium ({SHORT_MAX + 1}-{MEDIUM_MAX})",
                         f"Long (> {MEDIUM_MAX})"])
    ct = pd.crosstab(df["rating"], cat)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    t2 = ct.copy()
    t2.columns = [f"{c} n" for c in ct.columns]
    for c in ct.columns:
        t2[f"{c} %"] = pct[c].round(2)
    t2.insert(0, "rating", [f"{r}-star" for r in ct.index])
    log("\n" + t2.to_string(index=False))
    save_table(t2, out_dir, "table_E2_length_category_by_rating.csv")

    chi2, p, dof, _ = stats.chi2_contingency(ct.values)
    cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    log(f"\n  Chi-square (length category x rating): chi2 = {chi2:.2f}, df = {dof}, {fmt_p(p)}, "
        f"Cramer's V = {cramers_v:.3f}")
    log("  (Cramer's V guide for df* = 2: ~0.07 small, ~0.21 medium, ~0.35 large)")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bottom = np.zeros(len(pct))
    xs = np.arange(len(pct))
    for col, colour in zip(pct.columns, ORDINAL_3):
        vals = pct[col].values
        ax.bar(xs, vals, bottom=bottom, color=colour, edgecolor="white", linewidth=1.5,
               width=0.62, label=str(col))
        for x, v, b in zip(xs, vals, bottom):
            ax.text(x, b + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                    color=(TEXT if colour == ORDINAL_3[0] else "white"))
        bottom += vals
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r}-star" for r in pct.index])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Share of reviews")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    save_fig(fig, out_dir, "fig_E3_length_category_by_rating.png")


# ---------------------------------------------------------------------------
# 2. Vocabulary: unigrams and bigrams per rating
# ---------------------------------------------------------------------------
def normalise_for_ngrams(text):
    s = str(text).lower().replace("\u2019", "'")
    s = re.sub(r"\bcan't\b", "can not", s)
    s = re.sub(r"\bwon't\b", "will not", s)
    s = re.sub(r"n't\b", " not", s)
    return s


def vocabulary_analysis(df, out_dir):
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

    log("\n" + "=" * 70)
    log("MOST FREQUENT TERMS BY RATING")
    log("=" * 70)
    negations = {"no", "not", "nor", "never", "cannot"}
    extra = {"did", "does", "doing", "just", "really", "also", "im", "ive", "don", "didn", "doesn"}
    stop_unigram = sorted(set(ENGLISH_STOP_WORDS) | extra)               # negations removed
    stop_bigram = sorted((set(ENGLISH_STOP_WORDS) - negations) | extra)   # negations kept
    log("  Stop words: scikit-learn English list + " + ", ".join(sorted(extra)))
    log("  Bigrams keep negations (no, not, nor, never, cannot); n't is expanded to 'not'.")
    log(f"  A term must occur in at least {MIN_DF} reviews.")

    texts = df["clean_text"].map(normalise_for_ngrams)
    ratings = df["rating"].values
    reviews_per_rating = df["rating"].value_counts()
    tables = {}
    for kind, ngram, stop in [("unigrams", (1, 1), stop_unigram), ("bigrams", (2, 2), stop_bigram)]:
        cv = CountVectorizer(stop_words=stop, ngram_range=ngram, min_df=MIN_DF,
                             token_pattern=r"(?u)\b[a-z][a-z]+\b")
        X = cv.fit_transform(texts)
        vocab = np.array(cv.get_feature_names_out())
        rows = []
        for r in sorted(np.unique(ratings)):
            counts = np.asarray(X[ratings == r].sum(axis=0)).ravel()
            top = np.lexsort((vocab, -counts))[:TOP_N_TABLE]      # by count, ties alphabetical
            for rank, i in enumerate(top, start=1):
                rows.append({"rating": f"{r}-star", "rank": rank, "term": vocab[i], "count": int(counts[i]),
                             "per_1000_reviews": round(counts[i] / reviews_per_rating[r] * 1000, 1)})
        t = pd.DataFrame(rows)
        tables[kind] = t
        for r in sorted(np.unique(ratings)):
            sub = t[t["rating"] == f"{r}-star"].head(TOP_N_CHART)
            log(f"  {r}-star top {kind}: " + ", ".join(sub["term"]))
        save_table(t, out_dir, f"table_E{3 if kind == 'unigrams' else 4}_top_{kind}_by_rating.csv")

    # Figure E4: 1-star vs 5-star bigrams
    big = tables["bigrams"]
    lo, hi = f"{min(ratings)}-star", f"{max(ratings)}-star"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    xmax = big[big["rating"].isin([lo, hi]) & (big["rank"] <= TOP_N_CHART)]["per_1000_reviews"].max() * 1.22
    for ax, rating in zip(axes, [lo, hi]):
        sub = big[big["rating"] == rating].head(TOP_N_CHART).iloc[::-1]
        bars = ax.barh(sub["term"], sub["per_1000_reviews"], color=BLUE, edgecolor="white", height=0.7)
        for b in bars:
            ax.annotate(f"{b.get_width():.1f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
        ax.set_title(f"{rating} reviews", fontsize=11, loc="left", color=TEXT)
        ax.set_xlim(0, xmax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Occurrences per 1,000 reviews")
    fig.tight_layout(w_pad=2.5)
    save_fig(fig, out_dir, "fig_E4_top_bigrams_1_vs_5_star.png")


# ---------------------------------------------------------------------------
# 3. Threshold sensitivity (500-review pilot)
# ---------------------------------------------------------------------------
def threshold_analysis(data_dir, out_dir):
    path = data_dir / THRESHOLD_FILE
    log("\n" + "=" * 70)
    log("THRESHOLD SENSITIVITY (pilot sample)")
    log("=" * 70)
    if not path.exists():
        log(f"  {THRESHOLD_FILE} not found - skipped.")
        return
    t = pd.read_csv(path, encoding="utf-8-sig").sort_values("threshold")
    log(t.to_string(index=False))
    save_table(t, out_dir, "table_E5_threshold_sensitivity.csv")
    total = int(t["grouped_reviews"].iloc[0] + t["ungrouped_reviews"].iloc[0])
    log(f"  Pilot sample size: {total} reviews (see threshold_group_comparison.py)")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, col, ylabel, fmt in [(axes[0], "groups", "Groups formed", lambda v: f"{int(v)}"),
                                 (axes[1], "coverage_percent", "Reviews grouped (%)", lambda v: f"{v:.1f}%")]:
        ax.plot(t["threshold"], t[col], color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        for x, y in zip(t["threshold"], t[col]):
            on_line = abs(x - SELECTED_THRESHOLD) < 1e-9     # keep the label clear of the dashed line
            ax.annotate(fmt(y), (x, y), xytext=((6, 6) if on_line else (0, 7)), textcoords="offset points",
                        ha=("left" if on_line else "center"), fontsize=9, color=TEXT)
        ax.axvline(SELECTED_THRESHOLD, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.set_xticks(t["threshold"])
        ax.set_xticklabels([f"{v:.2f}" for v in t["threshold"]])
        ax.set_xlabel("Cosine-similarity threshold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, t[col].max() * 1.25)
        ax.annotate("selected", (SELECTED_THRESHOLD, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -2), textcoords="offset points", ha="left", va="top", fontsize=9,
                    color=MUTED)
    fig.tight_layout(w_pad=2.5)
    save_fig(fig, out_dir, "fig_E5_threshold_sensitivity.png")


# ---------------------------------------------------------------------------
# 4. Semantic groups: similarity, rating composition, input length
# ---------------------------------------------------------------------------
def describe_groups(groups, id_to_rating, label):
    ids = groups["review_ids"].map(split_field)
    texts = groups["reviews"].map(split_field)
    in_words = texts.map(lambda rs: sum(len(r.split()) for r in rs))
    ratings = ids.map(lambda xs: [id_to_rating.get(x) for x in xs])
    missing = int(ratings.map(lambda rs: sum(r is None for r in rs)).sum())
    ratings = ratings.map(lambda rs: [r for r in rs if r is not None])
    spread = ratings.map(lambda rs: (max(rs) - min(rs)) if rs else np.nan)
    distinct = ratings.map(lambda rs: len(set(rs)) if rs else np.nan)
    mixed = ratings.map(lambda rs: bool(rs) and min(rs) <= 2 and max(rs) >= 4)

    sizes = groups["group_size"].value_counts().sort_index()
    char = {
        "group_set": label,
        "groups": len(groups),
        "reviews_in_groups": int(groups["group_size"].sum()),
        "mean_group_size": round(groups["group_size"].mean(), 2),
        **{f"groups_size_{s}": int(sizes.get(s, 0)) for s in range(2, 6)},
        "min_similarity_mean": round(groups["min_similarity"].mean(), 4),
        "avg_similarity_mean": round(groups["avg_similarity"].mean(), 4),
        "avg_similarity_sd": round(groups["avg_similarity"].std(), 4),
        "avg_similarity_median": round(groups["avg_similarity"].median(), 4),
        "avg_similarity_min": round(groups["avg_similarity"].min(), 4),
        "avg_similarity_max": round(groups["avg_similarity"].max(), 4),
        "input_words_mean": round(in_words.mean(), 1),
        "input_words_median": float(in_words.median()),
        "input_words_max": int(in_words.max()),
    }
    comp = {
        "group_set": label,
        "groups": len(groups),
        **{f"pct_rating_spread_{s}": round((spread == s).mean() * 100, 2) for s in range(0, 5)},
        "pct_mixed_polarity_(<=2_and_>=4_star)": round(mixed.mean() * 100, 2),
        "mean_distinct_ratings": round(distinct.mean(), 2),
        "review_ids_not_found": missing,
    }
    return char, comp, spread, in_words


def group_analysis(df, data_dir, out_dir):
    log("\n" + "=" * 70)
    log("SEMANTIC GROUPS")
    log("=" * 70)
    id_to_rating = dict(zip(df["id"], df["rating"]))
    sets = []
    for fname, label in [(ALL_GROUPS_FILE, "All groups (10,000-review run)"),
                         (SELECTED_GROUPS_FILE, "Experimental sample (300 groups)")]:
        path = data_dir / fname
        if path.exists():
            sets.append((label, pd.read_csv(path, encoding="utf-8-sig")))
        else:
            log(f"  {fname} not found - skipped.")
    if not sets:
        return

    chars, comps, results = [], [], {}
    for label, g in sets:
        c, m, spread, in_words = describe_groups(g, id_to_rating, label)
        chars.append(c)
        comps.append(m)
        results[label] = (g, spread, in_words)
    t6, t7 = pd.DataFrame(chars), pd.DataFrame(comps)
    log(t6.T.to_string(header=False))
    save_table(t6, out_dir, "table_E6_group_characteristics.csv")
    log("\n" + t7.T.to_string(header=False))
    save_table(t7, out_dir, "table_E7_group_rating_composition.csv")
    if t7["review_ids_not_found"].sum() > 0:
        log("  WARNING: some review IDs were not found in the cleaned dataset.")

    label = "Experimental sample (300 groups)"
    if label not in results:
        label = sets[0][0]
    g, spread, in_words = results[label]
    log(f"\n  Figures E6-E8 use: {label}")

    # Figure E6: rating spread inside groups
    counts = spread.value_counts().reindex(range(0, 5), fill_value=0)
    pcts = counts / counts.sum() * 100
    names = ["Same\nrating", "1 star\napart", "2 stars\napart", "3 stars\napart", "4 stars\napart"]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    bars = ax.bar(names, pcts.values, color=BLUE, edgecolor="white", linewidth=1.5, width=0.6)
    for b, n in zip(bars, counts.values):
        ax.annotate(f"{b.get_height():.1f}% (n = {n})", (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9,
                    color=TEXT)
    ax.set_ylabel("Share of groups")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylim(0, max(pcts.max() * 1.2, 10))
    ax.set_xlabel("Difference between highest and lowest star rating in a group")
    ax.tick_params(axis="x", length=0)
    save_fig(fig, out_dir, "fig_E6_group_rating_spread.png")

    # Figure E7: average similarity histogram
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    lo = np.floor(g["avg_similarity"].min() * 100) / 100
    hi = np.ceil(g["avg_similarity"].max() * 100) / 100 + 0.01
    ax.hist(g["avg_similarity"], bins=np.arange(lo, hi, 0.01), color=BLUE, edgecolor="white", linewidth=0.8)
    med = g["avg_similarity"].median()
    ax.axvline(med, color=TEXT, linestyle="--", linewidth=1)
    ax.annotate(f"Median = {med:.3f}", (med, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                textcoords="offset points", fontsize=9.5, color=TEXT)
    ax.set_xlabel("Average pairwise cosine similarity within group")
    ax.set_ylabel("Number of groups")
    save_fig(fig, out_dir, "fig_E7_group_similarity_histogram.png")

    # Table / Figure E8: input length by group size
    rows = []
    for s, w in in_words.groupby(g["group_size"]):
        rows.append({"group_size": s, "groups": len(w), "mean_words": round(w.mean(), 1),
                     "sd_words": round(w.std(), 1), "median_words": w.median(), "min_words": w.min(),
                     "max_words": w.max()})
    t8 = pd.DataFrame(rows)
    log("\n" + t8.to_string(index=False))
    save_table(t8, out_dir, "table_E8_group_input_length_by_size.csv")
    rho, p = stats.spearmanr(g["group_size"], in_words)
    log(f"  Spearman (group size vs input words): rho = {rho:.3f}, {fmt_p(p)}")

    sizes = sorted(g["group_size"].unique())
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    styled_boxplot(ax, [in_words[g["group_size"] == s].values for s in sizes],
                   [f"{s} reviews\n(n = {(g['group_size'] == s).sum()})" for s in sizes])
    ax.set_ylabel("Input length (words per group)")
    save_fig(fig, out_dir, "fig_E8_group_input_length_by_size.png")


# ---------------------------------------------------------------------------
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Extended EDA for Chapter 4")
    ap.add_argument("--data-dir", default=str(here), help="folder with the CSV files (default: this script's folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: <data-dir>/eda_outputs)")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "eda_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    path = data_dir / DATASET_FILE
    if not path.exists():
        sys.exit(f"Could not find {DATASET_FILE} in {data_dir}. Put this script in the dataset folder.")
    log("Loading " + str(path))
    df = pd.read_csv(path, encoding="utf-8-sig")
    needed = {"id", "label", "clean_text", "word_count"}
    if not needed.issubset(df.columns):
        sys.exit(f"Expected columns {sorted(needed)}, found {list(df.columns)}")
    df["clean_text"] = df["clean_text"].astype(str)
    df["rating"] = df["label"].astype(int) + 1          # label 0-4 -> 1-5 stars
    log(f"Reviews: {len(df):,}")

    length_analysis(df, out_dir)
    vocabulary_analysis(df, out_dir)
    threshold_analysis(data_dir, out_dir)
    group_analysis(df, data_dir, out_dir)

    report = out_dir / "eda_report.txt"
    report.write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    print(f"\nDone. All outputs are in: {out_dir}")


if __name__ == "__main__":
    main()
