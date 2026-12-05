"""
model_output_analysis.py - analysis of the 900 generated summaries (Chapter 5)

What it does
    Uses the three 300-group result files (same 300 groups for every model) and writes
    tables (CSV) and charts (PNG, 300 dpi) on:
      M1  inference-time statistics (mean, SD, median, IQR, 95% bootstrap CI, outliers)
      M2  relative speed (ratio of means and of medians)
      M3  paired significance tests: Friedman + pairwise Wilcoxon (Holm-corrected)
          for inference time and summary length
      M4  input length vs inference time (Spearman correlation)
      M5  inference time by group size
      M6  output characteristics (summary length, compression, novel bigrams, copying)
      M7  rule-based output checks (template tokens, meta-text, markdown, missing final
          punctuation) + flagged_outputs.csv with every flagged summary to read yourself
      M8  (optional, --semantic) embedding similarity between each summary and its reviews

How to run
    1. Copy this file into the folder with the result CSVs (C:\\Users\\Anshul\\Desktop\\dataset).
    2. Open a terminal in that folder and run:
           python model_output_analysis.py
       Optional semantic-similarity check (uses the same all-MiniLM-L6-v2 model as the
       grouping step, so sentence-transformers must be installed):
           python model_output_analysis.py --semantic
    3. Results are written to the "analysis_outputs" folder; all key numbers are also in
       analysis_outputs\\analysis_report.txt.

Needs: pandas, numpy, matplotlib, scipy (sentence-transformers only for --semantic).
"""

import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODELS = {  # key: (result file, label used in tables/figures, colour)
    "phi3": ("phi3_300group_results.csv", "Phi-3 Mini", "#257de0"),
    "gemma": ("gemma_300group_results.csv", "Gemma 2 2B", "#f47230"),
    "mistral": ("mistral_300group_results.csv", "Mistral 7B", "#00b894"),
}
GROUPS_FILE = "selected_300_groups.csv"
EVAL_FILE = "human_evaluation_50_groups.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # same as full_semantic_grouping.py
SEED = 42
N_BOOT = 10000
OUTLIER_IQR = 3.0          # "extreme" outliers: above Q3 + 3 x IQR
COPY_FLAG_WORDS = 12       # flag a summary that copies >= 12 consecutive words from its input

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

# Rule-based output checks (all case-insensitive)
CHECKS = {
    "template_token_leak": re.compile(
        r"<\|(?:assistant|user|system|end|endoftext)\|>|\[/?INST\]|</?s>|<start_of_turn>|<end_of_turn>|<eos>|<bos>",
        re.I),
    "meta_text": re.compile(
        r"\*\*\s*(?:explanation|key aspects|main product aspects|summary|note|revised summary)"
        r"|please provide|this is a good summary|here is (?:a|the|your) (?:summary|revised)"
        r"|here's (?:a|the|your) summary|^\s*(?:summary|note|explanation)\s*:|customer reviews\s*:",
        re.I | re.M),
    "markdown_formatting": re.compile(r"\*\*|^\s*(?:[-*\u2022]|\d+[.)])\s+", re.M),
}
CHECK_LABELS = {
    "template_token_leak": "Chat-template token in output",
    "meta_text": "Meta-text / instructions",
    "markdown_formatting": "Markdown formatting",
    "no_final_punctuation": "No final punctuation",
    "long_verbatim_copy": f"Copies >= {COPY_FLAG_WORDS} words verbatim",
}
CHECK_AXIS_LABELS = {  # two-line versions for the chart
    "template_token_leak": "Chat-template\ntoken in output",
    "meta_text": "Meta-text /\ninstructions",
    "markdown_formatting": "Markdown\nformatting",
    "no_final_punctuation": "No final\npunctuation",
    "long_verbatim_copy": f"Copies >= {COPY_FLAG_WORDS}\nwords verbatim",
}
REPORT = []


def log(line=""):
    print(line)
    REPORT.append(line)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def save_table(df, out_dir, name):
    df.to_csv(out_dir / name, index=False, encoding="utf-8-sig")
    log(f"  table  -> {name}")


def save_fig(fig, out_dir, name):
    fig.savefig(out_dir / name)
    plt.close(fig)
    log(f"  figure -> {name}")


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower())


def split_reviews(text):
    return [r.strip() for r in str(text).split("||") if r.strip()]


def longest_copied_span(summary, source):
    """Length (in words) of the longest word sequence that appears verbatim in the input."""
    s, t = tokens(summary), tokens(source)
    best, n = 0, 1
    while n <= len(s):
        src = {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
        if any(tuple(s[i:i + n]) in src for i in range(len(s) - n + 1)):
            best, n = n, n + 1
        else:
            break
    return best


def novel_bigram_pct(summary, source):
    s, t = tokens(summary), tokens(source)
    sb = [tuple(s[i:i + 2]) for i in range(len(s) - 1)]
    if not sb:
        return np.nan
    tb = {tuple(t[i:i + 2]) for i in range(len(t) - 1)}
    return float(np.mean([b not in tb for b in sb]) * 100)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m, running = ok.sum(), 0.0
    for rank, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def paired_tests(wide, measure, labels):
    """Friedman test across models + pairwise Wilcoxon signed-rank (Holm-corrected)."""
    w = wide[labels].dropna()
    n, k = len(w), len(labels)
    fr = {"measure": measure, "n_groups": n}
    if n >= 3 and not np.allclose(w.values, w.values[:, [0]]):
        chi2, p = stats.friedmanchisquare(*[w[c].values for c in labels])
        fr.update({"friedman_chi2": round(chi2, 3), "df": k - 1, "p_value": p,
                   "kendalls_w": round(chi2 / (n * (k - 1)), 4)})
    else:
        fr.update({"friedman_chi2": np.nan, "df": k - 1, "p_value": np.nan, "kendalls_w": np.nan})
    rows = []
    for a, b in itertools.combinations(labels, 2):
        d = (w[a] - w[b]).values
        nz = d[d != 0]
        if len(nz) == 0:
            stat, p, rb = np.nan, 1.0, 0.0
        else:
            stat, p = stats.wilcoxon(w[a].values, w[b].values, zero_method="wilcox",
                                     alternative="two-sided")
            ranks = stats.rankdata(np.abs(nz))
            r_plus, r_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
            rb = (r_plus - r_minus) / (r_plus + r_minus)
        rows.append({"measure": measure, "model_1": a, "model_2": b, "n_pairs": n,
                     "median_1": round(float(np.median(w[a])), 3), "median_2": round(float(np.median(w[b])), 3),
                     "mean_difference_1_minus_2": round(float(d.mean()), 3),
                     "median_difference_1_minus_2": round(float(np.median(d)), 3),
                     "model_1_higher_in": int((d > 0).sum()), "model_2_higher_in": int((d < 0).sum()),
                     "ties": int((d == 0).sum()), "wilcoxon_W": stat, "p_value": p,
                     "rank_biserial_r": round(float(rb), 4)})
    pw = pd.DataFrame(rows)
    pw["p_holm"] = holm(pw["p_value"])
    return fr, pw


# ---------------------------------------------------------------------------
def load_data(data_dir):
    groups_path = data_dir / GROUPS_FILE
    if not groups_path.exists():
        sys.exit(f"Could not find {GROUPS_FILE} in {data_dir}")
    groups = pd.read_csv(groups_path, encoding="utf-8-sig")
    groups["group_id"] = groups["group_id"].astype(int)
    frames = []
    for key, (fname, label, _) in MODELS.items():
        path = data_dir / fname
        if not path.exists():
            sys.exit(f"Could not find {fname} in {data_dir}")
        r = pd.read_csv(path, encoding="utf-8-sig")
        time_col = "inference_time_sec" if "inference_time_sec" in r.columns else "inference_time_seconds"
        r = r.rename(columns={time_col: "time_sec"})
        r["group_id"] = r["group_id"].astype(int)
        if r["group_id"].duplicated().any():
            sys.exit(f"{fname}: duplicate group_id values found")
        r["model"] = label
        r["model_key"] = key
        r["run_order"] = np.arange(1, len(r) + 1)
        frames.append(r[["group_id", "model", "model_key", "run_order", "summary", "time_sec"]])
    long = pd.concat(frames, ignore_index=True)
    ids = [set(f["group_id"]) for f in frames]
    if not all(s == set(groups["group_id"]) for s in ids):
        log("WARNING: the result files do not contain exactly the same groups as selected_300_groups.csv")
    long = long.merge(groups[["group_id", "group_size", "avg_similarity", "reviews"]], on="group_id", how="left")
    long["summary"] = long["summary"].fillna("").astype(str)
    long["input_words"] = long["reviews"].map(lambda x: sum(len(r.split()) for r in split_reviews(x)))
    long["summary_words"] = long["summary"].map(lambda x: len(x.split()))
    eval_ids = set()
    if (data_dir / EVAL_FILE).exists():
        eval_ids = set(pd.read_csv(data_dir / EVAL_FILE, encoding="utf-8-sig")["group_id"].astype(int))
    long["in_evaluation_sample"] = long["group_id"].isin(eval_ids)
    return long, groups


def log_axis(ax):
    """Log-scaled y-axis labelled at 1-2-5 steps (2, 5, 10, 20, 50 ...)."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def boxplot_by_model(ax, long, column, labels, colours, log_scale=False, fmt="{:.1f}"):
    data = [long.loc[long["model"] == m, column].values for m in labels]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                    medianprops=dict(color="white", linewidth=2),
                    flierprops=dict(marker="o", markersize=4, markeredgewidth=0.6))
    for i, c in enumerate(colours):
        bp["boxes"][i].set(facecolor=c, edgecolor=c)
        for part in ("whiskers", "caps"):
            for line in bp[part][2 * i:2 * i + 2]:
                line.set(color=c, linewidth=1.2)
        bp["fliers"][i].set(markerfacecolor=c, markeredgecolor="white")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    if log_scale:
        log_axis(ax)
    for i, vals in enumerate(data, start=1):
        med = float(np.median(vals))
        ax.annotate(fmt.format(med), (i + 0.27, med), xytext=(2, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color=TEXT)


# ---------------------------------------------------------------------------
def efficiency_analysis(long, labels, colours, out_dir):
    log("\n" + "=" * 70)
    log("INFERENCE TIME")
    log("=" * 70)
    rng = np.random.default_rng(SEED)
    rows, outlier_lines = [], []
    for m in labels:
        sub = long[long["model"] == m].sort_values("run_order")
        t = sub["time_sec"].values
        q1, q3 = np.percentile(t, [25, 75])
        iqr = q3 - q1
        boot = rng.choice(t, size=(N_BOOT, len(t)), replace=True).mean(axis=1)
        lim = q3 + OUTLIER_IQR * iqr
        out = sub[sub["time_sec"] > lim]
        rows.append({"model": m, "n": len(t), "mean_sec": round(t.mean(), 2),
                     "mean_95ci_low": round(np.percentile(boot, 2.5), 2),
                     "mean_95ci_high": round(np.percentile(boot, 97.5), 2),
                     "sd_sec": round(t.std(ddof=1), 2), "cv_pct": round(t.std(ddof=1) / t.mean() * 100, 1),
                     "median_sec": round(np.median(t), 2), "q1_sec": round(q1, 2), "q3_sec": round(q3, 2),
                     "iqr_sec": round(iqr, 2), "min_sec": round(t.min(), 2), "max_sec": round(t.max(), 2),
                     "total_minutes": round(t.sum() / 60, 1), "first_group_time_sec": round(t[0], 2),
                     "extreme_outliers": len(out)})
        if len(out):
            outlier_lines.append(f"  {m}: > {lim:.1f} s -> " + ", ".join(
                f"group {g} ({s:.1f} s, {w} input words)" for g, s, w in
                zip(out["group_id"], out["time_sec"], out["input_words"])))
    t1 = pd.DataFrame(rows)
    log(t1.T.to_string(header=False))
    save_table(t1, out_dir, "table_M1_inference_time_stats.csv")
    log(f"\n  Extreme outliers (above Q3 + {OUTLIER_IQR:g} x IQR):")
    for line in outlier_lines or ["  none"]:
        log(line)

    ratios = []
    for a, b in itertools.combinations(labels, 2):
        ma, mb = t1.set_index("model").loc[a], t1.set_index("model").loc[b]
        ratios.append({"comparison": f"{b} vs {a}", "ratio_of_means": round(mb["mean_sec"] / ma["mean_sec"], 2),
                       "ratio_of_medians": round(mb["median_sec"] / ma["median_sec"], 2)})
    t2 = pd.DataFrame(ratios)
    log("\n" + t2.to_string(index=False))
    log("  (ratio > 1: the first-named model is slower; < 1: faster)")
    save_table(t2, out_dir, "table_M2_relative_speed.csv")

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    boxplot_by_model(ax, long, "time_sec", labels, colours, log_scale=True, fmt="{:.1f} s")
    ax.set_ylabel("Inference time per group (s, log scale)")
    save_fig(fig, out_dir, "fig_M1_inference_time_boxplot.png")
    return t1


def correlation_analysis(long, labels, colours, out_dir):
    log("\n" + "=" * 70)
    log("WHAT DRIVES INFERENCE TIME")
    log("=" * 70)
    rows = []
    for m in labels:
        sub = long[long["model"] == m]
        r1 = stats.spearmanr(sub["input_words"], sub["time_sec"])
        r2 = stats.spearmanr(sub["summary_words"], sub["time_sec"])
        r3 = stats.spearmanr(sub["group_size"], sub["time_sec"])
        rows.append({"model": m, "rho_input_words_vs_time": round(r1[0], 3), "p_input": r1[1],
                     "rho_summary_words_vs_time": round(r2[0], 3), "p_summary": r2[1],
                     "rho_group_size_vs_time": round(r3[0], 3), "p_group_size": r3[1]})
    t4 = pd.DataFrame(rows)
    log(t4.to_string(index=False))
    save_table(t4, out_dir, "table_M4_time_correlations.csv")

    t5 = (long.groupby(["model", "group_size"])["time_sec"]
          .agg(groups="count", mean_sec="mean", median_sec="median").round(2).reset_index())
    t5["model"] = pd.Categorical(t5["model"], labels, ordered=True)
    t5 = t5.sort_values(["model", "group_size"])
    log("\n" + t5.to_string(index=False))
    save_table(t5, out_dir, "table_M5_time_by_group_size.csv")

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m, c in zip(labels, colours):
        sub = long[long["model"] == m]
        rho = t4.set_index("model").loc[m, "rho_input_words_vs_time"]
        ax.scatter(sub["input_words"], sub["time_sec"], s=16, color=c, edgecolor="white", linewidth=0.5,
                   label=f"{m} (Spearman \u03c1 = {rho:.2f})", zorder=3)
    log_axis(ax)
    ax.set_xlabel("Input length (words in the review group)")
    ax.set_ylabel("Inference time (s, log scale)")
    ax.grid(axis="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, markerscale=1.6)
    save_fig(fig, out_dir, "fig_M2_time_vs_input_length.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    sizes = sorted(long["group_size"].unique())
    for m, c in zip(labels, colours):
        sub = t5[t5["model"] == m]
        ax.plot(sub["group_size"], sub["median_sec"], color=c, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=m, zorder=3)
        last = sub.iloc[-1]
        ax.annotate(f"{last['median_sec']:.1f} s", (last["group_size"], last["median_sec"]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s} reviews\n(n = {int((long['group_size'] == s).sum() / len(labels))})" for s in sizes])
    ax.set_xlim(min(sizes) - 0.3, max(sizes) + 0.5)
    ax.set_ylim(0, t5["median_sec"].max() * 1.15)
    ax.set_ylabel("Median inference time (s)")
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save_fig(fig, out_dir, "fig_M3_time_by_group_size.png")


def output_characteristics(long, labels, colours, out_dir):
    log("\n" + "=" * 70)
    log("OUTPUT CHARACTERISTICS")
    log("=" * 70)
    long["compression_ratio"] = long["summary_words"] / long["input_words"].replace(0, np.nan)
    long["novel_bigram_pct"] = [novel_bigram_pct(s, r) for s, r in zip(long["summary"], long["reviews"])]
    long["longest_copy_words"] = [longest_copied_span(s, r) for s, r in zip(long["summary"], long["reviews"])]
    long["words_per_sec"] = long["summary_words"] / long["time_sec"]
    rows = []
    for m in labels:
        sub = long[long["model"] == m]
        rows.append({"model": m,
                     "summary_words_mean": round(sub["summary_words"].mean(), 1),
                     "summary_words_sd": round(sub["summary_words"].std(), 1),
                     "summary_words_median": sub["summary_words"].median(),
                     "summary_words_min": sub["summary_words"].min(),
                     "summary_words_max": sub["summary_words"].max(),
                     "compression_ratio_median": round(sub["compression_ratio"].median(), 2),
                     "summaries_longer_than_input": int((sub["summary_words"] > sub["input_words"]).sum()),
                     "novel_bigram_pct_mean": round(sub["novel_bigram_pct"].mean(), 1),
                     "longest_copy_words_median": sub["longest_copy_words"].median(),
                     "longest_copy_words_max": sub["longest_copy_words"].max(),
                     "output_words_per_sec_median": round(sub["words_per_sec"].median(), 2)})
    t6 = pd.DataFrame(rows)
    log(t6.T.to_string(header=False))
    log("  compression ratio = summary words / input words; novel bigrams = % of summary word pairs")
    log("  not found in the input; words/sec includes prompt processing (time was measured around llm()).")
    save_table(t6, out_dir, "table_M6_output_characteristics.csv")

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    boxplot_by_model(ax, long, "summary_words", labels, colours, fmt="{:g}")
    ax.set_ylabel("Summary length (words)")
    ax.set_ylim(0, None)
    save_fig(fig, out_dir, "fig_M4_summary_length_boxplot.png")


def significance_tests(long, labels, out_dir, extra_measures=()):
    log("\n" + "=" * 70)
    log("PAIRED SIGNIFICANCE TESTS (same 300 groups for every model)")
    log("=" * 70)
    fr_rows, pw_all = [], []
    for col, name in [("time_sec", "inference_time_sec"), ("summary_words", "summary_words"), *extra_measures]:
        wide = long.pivot(index="group_id", columns="model", values=col)
        fr, pw = paired_tests(wide, name, labels)
        fr_rows.append(fr)
        pw_all.append(pw)
        log(f"  {name}: Friedman chi2 = {fr['friedman_chi2']}, df = {fr['df']}, {fmt_p(fr['p_value'])}, "
            f"Kendall's W = {fr['kendalls_w']}")
        for _, r in pw.iterrows():
            log(f"     {r['model_1']} vs {r['model_2']}: W = {r['wilcoxon_W']}, Holm {fmt_p(r['p_holm'])}, "
                f"r_rb = {r['rank_biserial_r']}, {r['model_1']} higher in {r['model_1_higher_in']}/"
                f"{r['n_pairs']} groups")
    log("  r_rb (matched-pairs rank-biserial) > 0 means model_1 has the higher values;"
        " |r| ~0.1 small, ~0.3 medium, ~0.5 large")
    save_table(pd.DataFrame(fr_rows), out_dir, "table_M3a_friedman_tests.csv")
    save_table(pd.concat(pw_all, ignore_index=True), out_dir, "table_M3b_pairwise_wilcoxon.csv")


def output_checks(long, labels, colours, out_dir):
    log("\n" + "=" * 70)
    log("RULE-BASED OUTPUT CHECKS")
    log("=" * 70)
    for name, rx in CHECKS.items():
        long[name] = long["summary"].map(lambda s, rx=rx: bool(rx.search(s)))
    long["no_final_punctuation"] = ~long["summary"].str.strip().str.contains(r"[.!?][\"')\]]*$", regex=True)
    long["long_verbatim_copy"] = long["longest_copy_words"] >= COPY_FLAG_WORDS
    flags = list(CHECK_LABELS)
    long["any_flag"] = long[flags].any(axis=1)

    rows = []
    for m in labels:
        sub = long[long["model"] == m]
        row = {"model": m, "summaries": len(sub)}
        for f in flags + ["any_flag"]:
            row[f"{f}_n"] = int(sub[f].sum())
            row[f"{f}_pct"] = round(sub[f].mean() * 100, 2)
        row["flagged_in_evaluation_sample"] = int((sub["any_flag"] & sub["in_evaluation_sample"]).sum())
        rows.append(row)
    t7 = pd.DataFrame(rows)
    log(t7.T.to_string(header=False))
    save_table(t7, out_dir, "table_M7_output_checks.csv")
    log("  These are automatic pattern checks. Read flagged_outputs.csv before reporting them -")
    log("  a summary can be flagged for more than one reason.")

    flagged = long[long["any_flag"]].copy()
    flagged["flag_reasons"] = flagged[flags].apply(lambda r: "; ".join(CHECK_LABELS[f] for f in flags if r[f]), axis=1)
    order = {k: i for i, k in enumerate(MODELS)}
    flagged = flagged.sort_values(["model_key", "group_id"], key=lambda c: c.map(order) if c.name == "model_key" else c)[
        ["model", "group_id", "flag_reasons", "in_evaluation_sample", "summary_words", "time_sec", "summary"]]
    save_table(flagged, out_dir, "flagged_outputs.csv")

    used = [f for f in flags if long[f].any()]
    if not used:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    width = 0.26
    xs = np.arange(len(used))
    top = 0
    for i, (m, c) in enumerate(zip(labels, colours)):
        sub = long[long["model"] == m]
        vals = [sub[f].mean() * 100 for f in used]
        ns = [int(sub[f].sum()) for f in used]
        bars = ax.bar(xs + (i - 1) * width, vals, width=width, color=c, edgecolor="white", linewidth=1.5, label=m)
        for b, n in zip(bars, ns):
            ax.annotate(str(n), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        top = max(top, max(vals))
    ax.set_xticks(xs)
    ax.set_xticklabels([CHECK_AXIS_LABELS[f] for f in used], fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(top * 1.25, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1 if top < 3 else 0))
    ax.set_ylabel("Share of 300 summaries (labels = count)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save_fig(fig, out_dir, "fig_M5_output_checks.png")


# ---------------------------------------------------------------------------
def load_encoder(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def semantic_similarity(long, labels, out_dir, encoder=None):
    log("\n" + "=" * 70)
    log("SEMANTIC SIMILARITY: SUMMARY vs ITS INPUT REVIEWS (all-MiniLM-L6-v2)")
    log("=" * 70)
    if encoder is None:
        try:
            encoder = load_encoder(EMBEDDING_MODEL)
        except Exception as e:  # missing package / model
            log(f"  Skipped: could not load the embedding model ({type(e).__name__}: {e})")
            return None
    reviews = long.drop_duplicates("group_id")[["group_id", "reviews"]]
    review_lists = {g: split_reviews(r) for g, r in zip(reviews["group_id"], reviews["reviews"])}
    unique_reviews = sorted({r for rs in review_lists.values() for r in rs})
    emb = encoder.encode(unique_reviews, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    emb = dict(zip(unique_reviews, np.asarray(emb, dtype=np.float32)))
    s_emb = np.asarray(encoder.encode(long["summary"].tolist(), batch_size=64, show_progress_bar=True,
                                      normalize_embeddings=True), dtype=np.float32)
    centroid_sim, mean_sim = [], []
    for g, v in zip(long["group_id"], s_emb):
        R = np.vstack([emb[r] for r in review_lists[g]])
        c = R.mean(axis=0)
        c = c / (np.linalg.norm(c) or 1.0)
        centroid_sim.append(float(v @ c))
        mean_sim.append(float((R @ v).mean()))
    long["sim_to_group_centroid"] = centroid_sim
    long["mean_sim_to_reviews"] = mean_sim
    rows = []
    for m in labels:
        sub = long[long["model"] == m]
        rows.append({"model": m,
                     "centroid_sim_mean": round(sub["sim_to_group_centroid"].mean(), 4),
                     "centroid_sim_sd": round(sub["sim_to_group_centroid"].std(), 4),
                     "centroid_sim_median": round(sub["sim_to_group_centroid"].median(), 4),
                     "mean_review_sim_mean": round(sub["mean_sim_to_reviews"].mean(), 4),
                     "lowest_centroid_sim": round(sub["sim_to_group_centroid"].min(), 4),
                     "lowest_group_id": int(sub.loc[sub["sim_to_group_centroid"].idxmin(), "group_id"])})
    t8 = pd.DataFrame(rows)
    log(t8.T.to_string(header=False))
    save_table(t8, out_dir, "table_M8_semantic_similarity.csv")
    long[["model", "group_id", "sim_to_group_centroid", "mean_sim_to_reviews"]].to_csv(
        out_dir / "semantic_similarity_per_summary.csv", index=False, encoding="utf-8-sig")
    log("  per-summary values -> semantic_similarity_per_summary.csv")
    return ("sim_to_group_centroid", "semantic_similarity_centroid")


# ---------------------------------------------------------------------------
def main(argv=None, encoder=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Analysis of model outputs for Chapter 5")
    ap.add_argument("--data-dir", default=str(here), help="folder with the CSV files (default: this script's folder)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: <data-dir>/analysis_outputs)")
    ap.add_argument("--semantic", action="store_true", help="also compute embedding similarity (needs sentence-transformers)")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "analysis_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORT.clear()

    long, _ = load_data(data_dir)
    labels = [v[1] for v in MODELS.values()]
    colours = [v[2] for v in MODELS.values()]
    log(f"Loaded {len(long)} summaries ({long['group_id'].nunique()} groups x {len(labels)} models)")
    log(f"Groups also in the 50-group evaluation file: {long.loc[long['in_evaluation_sample'], 'group_id'].nunique()}")

    efficiency_analysis(long, labels, colours, out_dir)
    correlation_analysis(long, labels, colours, out_dir)
    output_characteristics(long, labels, colours, out_dir)
    extra = []
    if args.semantic:
        res = semantic_similarity(long, labels, out_dir, encoder=encoder)
        if res:
            extra.append(res)
    significance_tests(long, labels, out_dir, extra_measures=extra)
    output_checks(long, labels, colours, out_dir)

    (out_dir / "analysis_report.txt").write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    print(f"\nDone. All outputs are in: {out_dir}")


if __name__ == "__main__":
    main()
