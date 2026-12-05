"""
evaluation_stats.py - statistics for the 50-group quality evaluation (Chapter 5)

What it does
    Reads human_evaluation_50_groups.csv AFTER the 1-5 scores have been filled in and writes:
      Q1  descriptives per model and metric (n, mean, SD, median, 95% CI) + core quality
      Q2  a compact "mean (SD)" table in the layout of Table 5.1
      Q3  score distribution (% of 1s, 2s ... 5s) per model and metric
      Q4  Friedman test per metric (paired by group) with Kendall's W
      Q5  pairwise Wilcoxon signed-rank tests, Holm-corrected, with rank-biserial effect sizes
      fig_Q1  mean scores with 95% confidence intervals
    Optional: --rater2 <file> compares two sets of scores for the same 150 summaries
    (for example your own scores and AI-assisted scores) and writes Q6 agreement statistics
    (exact agreement, agreement within 1 point, quadratic-weighted kappa, Spearman rho).

    Core quality = mean of relevance, faithfulness, aspect coverage and sentiment consistency
    (readability is reported separately as supplementary, as in the thesis).
    Blind labels are decoded with the mapping from prepare_evaluation.py:
        Model A = Phi-3 Mini, Model B = Gemma 2 2B, Model C = Mistral 7B

How to run
    1. Fill the 15 score columns (1-5) in human_evaluation_50_groups.csv and save it
       (CSV or Excel .xlsx both work).
    2. Put this file in the same folder and run:
           python evaluation_stats.py
       or for another file:
           python evaluation_stats.py --file my_scores.xlsx
       agreement between two raters:
           python evaluation_stats.py --file human_evaluation_50_groups.csv --rater2 ai_scores.csv
    3. Results are written to the "evaluation_outputs" folder (evaluation_report.txt has all numbers).

Needs: pandas, numpy, scipy, matplotlib, scikit-learn (openpyxl only for .xlsx files).
"""

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DEFAULT_FILE = "human_evaluation_50_groups.csv"
BLIND_MAPPING = {"a": "Phi-3 Mini", "b": "Gemma 2 2B", "c": "Mistral 7B"}   # from prepare_evaluation.py
COLOURS = {"Phi-3 Mini": "#257de0", "Gemma 2 2B": "#f47230", "Mistral 7B": "#00b894"}
CORE = ["relevance", "faithfulness", "aspect_coverage", "sentiment_consistency"]
SUPPLEMENTARY = ["readability"]
METRICS = CORE + SUPPLEMENTARY
MEASURES = METRICS + ["core_quality"]
NICE = {"relevance": "Relevance", "faithfulness": "Faithfulness", "aspect_coverage": "Aspect coverage",
        "sentiment_consistency": "Sentiment consistency", "readability": "Readability*",
        "core_quality": "Core quality"}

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


# ---------------------------------------------------------------------------
# Reading and validating the score file
# ---------------------------------------------------------------------------
def read_any(path):
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        try:
            return pd.read_excel(path)
        except ImportError:
            sys.exit("Reading Excel files needs openpyxl:  pip install openpyxl  (or save the file as CSV)")
    last_error = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as fh:
                header = fh.readline()
            sep = ";" if header.count(";") > header.count(",") else ","   # Excel in some regions saves with ;
            return pd.read_csv(path, encoding=enc, sep=sep)
        except UnicodeDecodeError as e:
            last_error = e
        except pd.errors.ParserError as e:
            sys.exit(f"Could not read {path.name}: {e}\nTip: save it again from Excel as 'CSV UTF-8' or as .xlsx")
    sys.exit(f"Could not read {path}: {last_error}")


def score_columns():
    return {f"model_{k}_{m}": (BLIND_MAPPING[k], m) for k in BLIND_MAPPING for m in METRICS}


def load_scores(path, label="scores"):
    if not path.exists():
        sys.exit(f"File not found: {path}")
    df = read_any(path)
    df.columns = [str(c).strip() for c in df.columns]
    cols = score_columns()
    missing = [c for c in cols if c not in df.columns]
    if "group_id" not in df.columns or missing:
        sys.exit(f"{path.name}: expected group_id and the 15 score columns; missing: {missing or ['group_id']}")
    if df["group_id"].duplicated().any():
        sys.exit(f"{path.name}: duplicate group_id values")

    rows, problems = [], []
    for col, (model, metric) in cols.items():
        raw = df[col]
        txt = raw.astype(str).str.strip().str.replace(",", ".", regex=False)
        blank = raw.isna() | txt.isin(["", "nan", "None"])
        num = pd.to_numeric(txt.where(~blank), errors="coerce")
        for gid, value in zip(df.loc[~blank & num.isna(), "group_id"], raw[~blank & num.isna()]):
            problems.append(f"group {gid}, {col}: '{value}' is not a number")
        bad = num.notna() & ((num < 1) | (num > 5))
        for gid, value in zip(df.loc[bad, "group_id"], num[bad]):
            problems.append(f"group {gid}, {col}: {value:g} is outside 1-5")
        num = num.where(~bad)
        for gid, score in zip(df["group_id"], num):
            rows.append({"group_id": gid, "model": model, "metric": metric, "score": score})
    long = pd.DataFrame(rows)
    filled = int(long["score"].notna().sum())
    log(f"{label}: {path.name} - {filled} of {len(long)} score cells filled with a valid 1-5 value")
    if problems:
        log(f"  {len(problems)} cell(s) ignored:")
        for p in problems[:30]:
            log("   - " + p)
        if len(problems) > 30:
            log(f"   ... and {len(problems) - 30} more")
    non_int = long["score"].notna() & (long["score"] % 1 != 0)
    if non_int.any():
        log(f"  Note: {int(non_int.sum())} score(s) are not whole numbers (the rubric uses 1-5 integers).")
    return long, filled


def add_core_quality(long):
    wide = long.pivot_table(index=["group_id", "model"], columns="metric", values="score", aggfunc="first")
    wide = wide.reindex(columns=METRICS)
    core = wide[CORE].mean(axis=1).where(wide[CORE].notna().all(axis=1))
    cq = core.rename("score").reset_index()
    cq["metric"] = "core_quality"
    return pd.concat([long, cq[["group_id", "model", "metric", "score"]]], ignore_index=True)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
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


def paired_tests(w, measure, labels):
    w = w[labels].dropna()
    n, k = len(w), len(labels)
    fr = {"measure": measure, "n_groups": n, "friedman_chi2": np.nan, "df": k - 1, "p_value": np.nan,
          "kendalls_w": np.nan}
    if n >= 3 and not np.allclose(w.values, w.values[:, [0]]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chi2, p = stats.friedmanchisquare(*[w[c].values for c in labels])
        if np.isfinite(chi2):
            fr.update({"friedman_chi2": round(chi2, 3), "p_value": p, "kendalls_w": round(chi2 / (n * (k - 1)), 4)})
    rows = []
    for a, b in itertools.combinations(labels, 2):
        d = (w[a] - w[b]).values
        nz = d[d != 0]
        if len(nz) == 0:
            stat, p, rb = np.nan, 1.0, 0.0
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, p = stats.wilcoxon(w[a].values, w[b].values, zero_method="wilcox", alternative="two-sided")
            ranks = stats.rankdata(np.abs(nz))
            r_plus, r_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
            rb = (r_plus - r_minus) / (r_plus + r_minus)
        rows.append({"measure": measure, "model_1": a, "model_2": b, "n_pairs": n,
                     "mean_1": round(float(w[a].mean()), 3) if n else np.nan,
                     "mean_2": round(float(w[b].mean()), 3) if n else np.nan,
                     "mean_difference_1_minus_2": round(float(d.mean()), 3) if n else np.nan,
                     "model_1_higher_in": int((d > 0).sum()), "model_2_higher_in": int((d < 0).sum()),
                     "ties": int((d == 0).sum()), "wilcoxon_W": stat, "p_value": p,
                     "rank_biserial_r": round(float(rb), 4)})
    pw = pd.DataFrame(rows)
    pw["p_holm"] = holm(pw["p_value"])
    return fr, pw


def describe(long, labels, out_dir):
    log("\n" + "=" * 70)
    log("DESCRIPTIVE STATISTICS")
    log("=" * 70)
    rows = []
    for measure in MEASURES:
        for m in labels:
            s = long[(long["metric"] == measure) & (long["model"] == m)]["score"].dropna()
            n = len(s)
            mean = s.mean() if n else np.nan
            sd = s.std(ddof=1) if n > 1 else np.nan
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append({"measure": measure, "model": m, "n": n, "mean": round(mean, 3), "sd": round(sd, 3),
                         "median": s.median() if n else np.nan,
                         "ci95_low": round(max(1.0, mean - half), 3) if n > 1 else np.nan,
                         "ci95_high": round(min(5.0, mean + half), 3) if n > 1 else np.nan,
                         "pct_scored_5": round((s == 5).mean() * 100, 1) if n else np.nan})
    t1 = pd.DataFrame(rows)
    save_table(t1, out_dir, "table_Q1_quality_descriptives.csv")

    t2 = pd.DataFrame({"measure": [NICE[x] for x in MEASURES]})
    for m in labels:
        sub = t1[t1["model"] == m].set_index("measure")
        t2[m] = [f"{sub.loc[x, 'mean']:.2f} ({sub.loc[x, 'sd']:.2f})" if sub.loc[x, "n"] > 1 else "n/a"
                 for x in MEASURES]
    log(t2.to_string(index=False))
    log("  values = mean (SD); * readability is supplementary and not part of core quality")
    save_table(t2, out_dir, "table_Q2_quality_summary_mean_sd.csv")

    dist = []
    for measure in METRICS:
        for m in labels:
            s = long[(long["metric"] == measure) & (long["model"] == m)]["score"].dropna()
            row = {"measure": measure, "model": m, "n": len(s)}
            for v in range(1, 6):
                row[f"pct_{v}"] = round((s == v).mean() * 100, 1) if len(s) else np.nan
            dist.append(row)
    save_table(pd.DataFrame(dist), out_dir, "table_Q3_score_distribution.csv")
    return t1


def tests(long, labels, out_dir):
    log("\n" + "=" * 70)
    log("PAIRED SIGNIFICANCE TESTS (same groups scored for all three models)")
    log("=" * 70)
    fr_rows, pw_all = [], []
    for measure in MEASURES:
        w = long[long["metric"] == measure].pivot_table(index="group_id", columns="model", values="score",
                                                        aggfunc="first").reindex(columns=labels)
        fr, pw = paired_tests(w, measure, labels)
        fr_rows.append(fr)
        pw_all.append(pw)
    fr = pd.DataFrame(fr_rows)
    fr["p_holm_across_measures"] = holm(fr["p_value"])
    pw = pd.concat(pw_all, ignore_index=True)
    for _, r in fr.iterrows():
        log(f"  {NICE[r['measure']]}: n = {r['n_groups']}, Friedman chi2 = {r['friedman_chi2']}, "
            f"{fmt_p(r['p_value'])} (Holm across measures {fmt_p(r['p_holm_across_measures'])}), "
            f"Kendall's W = {r['kendalls_w']}")
        for _, q in pw[pw["measure"] == r["measure"]].iterrows():
            log(f"     {q['model_1']} vs {q['model_2']}: mean diff = {q['mean_difference_1_minus_2']}, "
                f"Holm {fmt_p(q['p_holm'])}, r_rb = {q['rank_biserial_r']}, "
                f"higher/lower/tied = {q['model_1_higher_in']}/{q['model_2_higher_in']}/{q['ties']}")
    log("  Wilcoxon drops tied pairs (zero differences); with many tied scores the tests have little power.")
    log("  r_rb > 0 means model_1 scored higher; |r| ~0.1 small, ~0.3 medium, ~0.5 large.")
    save_table(fr, out_dir, "table_Q4_friedman_tests.csv")
    save_table(pw, out_dir, "table_Q5_pairwise_wilcoxon.csv")


def plot_means(t1, labels, out_dir):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    xs = np.arange(len(MEASURES))
    offs = np.linspace(-0.22, 0.22, len(labels))
    lows = []
    for off, m in zip(offs, labels):
        sub = t1[t1["model"] == m].set_index("measure").reindex(MEASURES)
        ok = sub["n"] > 1
        x = xs[ok.values] + off
        y = sub.loc[ok, "mean"].values
        lo = y - sub.loc[ok, "ci95_low"].values
        hi = sub.loc[ok, "ci95_high"].values - y
        lows.extend(sub.loc[ok, "ci95_low"].values)
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o", color=COLOURS.get(m, TEXT), ecolor=COLOURS.get(m, TEXT),
                    elinewidth=1.6, capsize=3, markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                    label=m, zorder=3)
    ax.axvline(len(MEASURES) - 1.5, color=AXIS, linewidth=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([NICE[x].replace(" ", "\n", 1) for x in MEASURES], fontsize=10)
    ax.tick_params(axis="x", length=0)
    bottom = np.floor((min(lows) if lows else 1) * 10) / 10 - 0.1
    ax.set_ylim(max(1.0, bottom), 5.08)
    ax.set_ylabel("Mean score (1-5) with 95% CI")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.savefig(out_dir / "fig_Q1_quality_means_ci.png")
    plt.close(fig)
    log("  figure -> fig_Q1_quality_means_ci.png")


def agreement(long1, long2, out_dir):
    from sklearn.metrics import cohen_kappa_score

    log("\n" + "=" * 70)
    log("AGREEMENT BETWEEN THE TWO SETS OF SCORES")
    log("=" * 70)
    m = long1.merge(long2, on=["group_id", "model", "metric"], suffixes=("_1", "_2"))
    m = m[m["metric"].isin(METRICS)].dropna(subset=["score_1", "score_2"])
    rows = []
    for metric in METRICS + ["all_metrics"]:
        s = m if metric == "all_metrics" else m[m["metric"] == metric]
        n = len(s)
        row = {"metric": metric, "n_pairs": n}
        if n:
            a, b = s["score_1"].round().astype(int), s["score_2"].round().astype(int)
            row["exact_agreement_pct"] = round((a == b).mean() * 100, 1)
            row["within_1_point_pct"] = round(((a - b).abs() <= 1).mean() * 100, 1)
            row["mean_difference_2_minus_1"] = round((s["score_2"] - s["score_1"]).mean(), 3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kappa = cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5])
                rho = stats.spearmanr(a, b)[0] if a.nunique() > 1 and b.nunique() > 1 else np.nan
            row["weighted_kappa_quadratic"] = round(float(kappa), 3) if np.isfinite(kappa) else np.nan
            row["spearman_rho"] = round(float(rho), 3) if np.isfinite(rho) else np.nan
        rows.append(row)
    t6 = pd.DataFrame(rows)
    log(t6.to_string(index=False))
    log("  kappa guide (Landis & Koch): 0.21-0.40 fair, 0.41-0.60 moderate, 0.61-0.80 substantial, >0.80 almost perfect")
    log("  When nearly all scores are 5, kappa can be low even with high raw agreement - report both.")
    save_table(t6, out_dir, "table_Q6_rater_agreement.csv")


# ---------------------------------------------------------------------------
def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Statistics for the 50-group quality evaluation")
    ap.add_argument("--file", default=None, help=f"scored file (default: {DEFAULT_FILE} next to this script)")
    ap.add_argument("--rater2", default=None, help="optional second scored file (same layout) for agreement")
    ap.add_argument("--out-dir", default=None, help="output folder (default: evaluation_outputs next to the file)")
    args = ap.parse_args(argv)
    REPORT.clear()

    path = Path(args.file) if args.file else here / DEFAULT_FILE
    out_dir = Path(args.out_dir) if args.out_dir else path.resolve().parent / "evaluation_outputs"
    labels = list(BLIND_MAPPING.values())
    log("Model A = Phi-3 Mini, Model B = Gemma 2 2B, Model C = Mistral 7B (mapping from prepare_evaluation.py)")

    long, filled = load_scores(path, "Rater 1")
    if filled == 0:
        log("\nNo scores found yet - all 15 score columns are empty.")
        log("Fill each summary with 1-5 for relevance, faithfulness, aspect_coverage,")
        log("sentiment_consistency and readability, save the file, and run this script again.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    complete = long.groupby(["group_id", "model"])["score"].apply(lambda s: s.notna().all())
    log(f"  summaries with all 5 metrics scored: {int(complete.sum())} of {len(complete)}")

    long = add_core_quality(long)
    t1 = describe(long, labels, out_dir)
    tests(long, labels, out_dir)
    plot_means(t1, labels, out_dir)
    long.to_csv(out_dir / "scores_long_format.csv", index=False, encoding="utf-8-sig")

    if args.rater2:
        long2, filled2 = load_scores(Path(args.rater2), "Rater 2")
        if filled2:
            agreement(long[long["metric"].isin(METRICS)], long2, out_dir)
        else:
            log("Rater 2 file has no scores - agreement skipped.")

    (out_dir / "evaluation_report.txt").write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    print(f"\nDone. All outputs are in: {out_dir}")


if __name__ == "__main__":
    main()
