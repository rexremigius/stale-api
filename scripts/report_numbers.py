"""Tables and figures for the final report, built from the committed run outputs.

    python scripts/report_numbers.py --out ../report

Reads results/runs/<model>/eval.jsonl and prior.csv, plus the logprob_<condition>.csv files of
the self-hosted models, and writes tables/*.tex, figures/*.pdf and *.png, and numbers.json under
--out. A model with no eval.jsonl yet shows up as "run pending", so rerunning after a new run
fills it in. Rates match stale_api/analysis.py (samples with code, old API from static or runtime
evidence). Intervals: 95% cluster bootstrap over items, 4000 resamples, seed 6180.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run as a plain script, so stale_api isn't importable from scripts/ otherwise
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "report"  # set from --out in main()
TABLES, FIGURES = OUT / "tables", OUT / "figures"

MODELS = [  # key, short label, owner of the run
    ("qwen2.5-coder-1.5b", "Qwen 1.5B", "Rex"),
    ("qwen2.5-coder-7b", "Qwen 7B", "Rex"),
    ("qwen2.5-coder-32b-api", "Qwen 32B", "Rex"),
    ("gemma-4-31b-api", "Gemma 31B", "Varun"),
    ("gemini-3.1-flash-lite", "Flash-Lite", "Varun"),
]
CONDS = ["no_docs", "full_docs_top", "full_docs_bottom", "changelog_top", "changelog_bottom",
         "docs_warning_top", "docs_warning_bottom", "full_docs_padded_top", "full_docs_padded_bottom"]
COND_LABEL = {
    "no_docs": "No docs", "full_docs_top": "Full docs, top", "full_docs_bottom": "Full docs, bottom",
    "changelog_top": "Release note, top", "changelog_bottom": "Release note, bottom",
    "docs_warning_top": "Docs + warning, top", "docs_warning_bottom": "Docs + warning, bottom",
    "full_docs_padded_top": "Padded docs, top", "full_docs_padded_bottom": "Padded docs, bottom",
}
DOCS = CONDS[1:]
B, SEED = 4000, 6180
SLOT = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac"]  # validated order from stale_api/analysis.py
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GAP = r"\textcolor{gray}{--}"  # a model whose run isn't in yet


def load(model: str) -> pd.DataFrame | None:
    p = RUNS / model / "eval.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.open() if line.strip()]
    df = pd.DataFrame(rows)
    df = df[df["exec_status"] != "no_code"].copy()
    df["old"] = df["uses_old"].astype(bool)
    df["pass_"] = df["passed"].astype(bool)
    df["hidden"] = df["old_api_outcome"] == "silent_pass"
    df["caught"] = df["old_api_outcome"].isin(["silent_wrong", "silent_other"])
    df["hard"] = df["old_api_outcome"] == "hard_crash"
    df["synthetic"] = df["kind"] == "synthetic"
    return df


def counts(df: pd.DataFrame, col: str, items: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(items x conditions) matrices of the count of `col` and of samples with code."""
    g = df.groupby(["item_id", "condition"])
    num = g[col].sum().unstack().reindex(index=items, columns=CONDS).fillna(0).to_numpy()
    den = g.size().unstack().reindex(index=items, columns=CONDS).fillna(0).to_numpy()
    return num, den


def boot_weights(n_items: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n_items, size=(B, n_items))
    w = np.zeros((B, n_items))
    np.add.at(w, (np.repeat(np.arange(B), n_items), idx.ravel()), 1)
    return w


def rate_ci(num, den, w, cols):
    """Pooled rate over the given condition columns, with its bootstrap interval."""
    c = [CONDS.index(x) for x in cols]
    n, d = num[:, c].sum(1), den[:, c].sum(1)
    point = n.sum() / d.sum()
    boots = (w @ n) / (w @ d)
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5), boots


def diff_ci(num, den, w, a, b):
    pa, *_, ba = rate_ci(num, den, w, a)
    pb, *_, bb = rate_ci(num, den, w, b)
    d = ba - bb
    return pa - pb, np.percentile(d, 2.5), np.percentile(d, 97.5)


def f2(x):
    return f"$-${-x:.2f}" if x < 0 else f"{x:.2f}"


def ci_cell(p, lo, hi):
    return rf"{p:.2f} \ci{{{lo:.2f}}}{{{hi:.2f}}}"


def signed(x):
    return "0.00" if round(x, 2) == 0 else f"{x:+.2f}"


def sdiff(d, lo, hi):
    star = r"^{\ast}" if (lo > 0 or hi < 0) else ""
    return rf"${signed(d)}{star}$ \ci{{{signed(lo)}}}{{{signed(hi)}}}"


BUCKET_STYLE = [  # ordinal: one hue, light to dark, plus a distinct shape per bucket
    ("before", "#9d86e9", "o", "before cutoff"), ("near", "#6a4ce2", "s", "near cutoff"),
    ("after", "#3b2391", "^", "after cutoff"), ("synthetic", "#8a8a8a", "D", "synthetic"),
]


def fig_prior(data, models) -> None:
    """Docs adherence vs prior strength, one panel per model with data, one point per item."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have = [(k, lab) for k, lab, _ in models if data[k] is not None]
    ncol = len(have) if len(have) <= 4 else 3
    nrow = -(-len(have) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5, (1.95 if ncol <= 3 else 1.6) * nrow + 0.45), sharex=True, sharey=True, squeeze=False)
    rng = np.random.default_rng(SEED)
    for ax, (k, lab) in zip(axes.flat, have):
        df = data[k]
        g = df.assign(phase=np.where(df["condition"] == "no_docs", "no_docs", "docs"))
        per = g.groupby(["item_id", "phase"])["old"].mean().unstack()
        meta = df.groupby("item_id").agg(kind=("kind", "first"), bucket=("cutoff_bucket", "first"))
        per = per.join(meta)
        per["group"] = np.where(per["kind"] == "synthetic", "synthetic", per["bucket"].fillna("before"))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=6.5, length=0)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.plot([0, 1], [1, 0], color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        for name, color, marker, label in BUCKET_STYLE:
            q = per[per["group"] == name]
            if q.empty:
                continue
            jx = rng.uniform(-0.02, 0.02, len(q))
            jy = rng.uniform(-0.02, 0.02, len(q))
            x, y = q["no_docs"].to_numpy() + jx, 1 - q["docs"].to_numpy() + jy
            if name == "synthetic":
                ax.scatter(x, y, s=16, marker=marker, facecolor="white", edgecolor=color, linewidth=1.0, zorder=3, label=label)
            else:
                ax.scatter(x, y, s=18, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=4, label=label)
        ax.set_title(lab, fontsize=7.5, color=INK, loc="left")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
    for ax in axes.flat[len(have):]:
        ax.set_visible(False)
    fig.supxlabel("Prior strength: old-API rate with no docs", fontsize=7, color=INK2, y=0.02)
    fig.supylabel("Docs adherence (no old API)", fontsize=7, color=INK2, x=0.01)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0.02, 0.04, 1, 0.9))
    fig.savefig(FIGURES / "fig_prior.pdf")
    fig.savefig(FIGURES / "fig_prior.png", dpi=200)
    plt.close(fig)


def main() -> None:
    global OUT, TABLES, FIGURES
    ap = argparse.ArgumentParser(description="Build the report's tables and figures from results/runs/.")
    ap.add_argument("--out", default=str(OUT), help="folder that gets tables/, figures/ and numbers.json")
    OUT = Path(ap.parse_args().out).resolve()
    TABLES, FIGURES = OUT / "tables", OUT / "figures"
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = {k: load(k) for k, _, _ in MODELS}
    have = [(k, lab) for k, lab, _ in MODELS if data[k] is not None]
    nums: dict = {"models": {}}

    # Per-condition old-API rate (main table + figure)
    rates = {}
    for k, lab, _ in MODELS:
        df = data[k]
        if df is None:
            continue
        items = sorted(df["item_id"].unique())
        w = boot_weights(len(items))
        m = {"n_items": len(items), "n_samples": int(len(df)), "rate": {}, "pass": {}}
        old, den = counts(df, "old", items)
        pas, _ = counts(df, "pass_", items)
        for c in CONDS:
            p, lo, hi, _ = rate_ci(old, den, w, [c])
            pp, plo, phi, _ = rate_ci(pas, den, w, [c])
            m["rate"][c] = (p, lo, hi)
            m["pass"][c] = (pp, plo, phi)
        m["rate"]["docs_pooled"] = rate_ci(old, den, w, DOCS)[:3]
        rates[k] = m
        nums["models"][k] = {"n_items": len(items), "n_samples": int(len(df)),
                             "old_rate": {c: m["rate"][c] for c in CONDS + ["docs_pooled"]},
                             "pass_rate": {c: m["pass"][c] for c in CONDS}}

    head = " & ".join(rf"\textbf{{{lab}}}" for _, lab, _ in MODELS)
    lines = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule",
             rf"Condition & {head} \\", r"\midrule"]
    for c in CONDS:
        cells = [ci_cell(*rates[k]["rate"][c]) if k in rates else GAP for k, _, _ in MODELS]
        lines.append(rf"{COND_LABEL[c]} & " + " & ".join(cells) + r" \\")
        if c == "no_docs":
            lines.append(r"\midrule")
    lines += [r"\midrule",
              r"All docs conditions & " + " & ".join(ci_cell(*rates[k]["rate"]["docs_pooled"]) if k in rates else GAP
                                                      for k, _, _ in MODELS) + r" \\",
              r"Pass rate, no docs & " + " & ".join(f2(rates[k]["pass"]["no_docs"][0]) if k in rates else GAP for k, _, _ in MODELS) + r" \\",
              r"Pass rate, release note (bottom) & " + " & ".join(f2(rates[k]["pass"]["changelog_bottom"][0]) if k in rates else GAP for k, _, _ in MODELS) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (TABLES / "appendix_rates.tex").write_text("\n".join(lines) + "\n")

    # Main table: old-API rate by item kind (point estimates)
    groups = [("No docs", ["no_docs"]), ("Release note", ["changelog_top", "changelog_bottom"]),
              ("Full docs", ["full_docs_top", "full_docs_bottom"]), ("All docs", DOCS)]
    lines = [r"\begin{tabular}{l" + "c" * (2 * len(groups)) + "}", r"\toprule",
             r" & \multicolumn{%d}{c}{\textbf{Real items} (21)} & \multicolumn{%d}{c}{\textbf{Synthetic items} (20)} \\" % (len(groups), len(groups)),
             rf"\cmidrule(lr){{2-{1 + len(groups)}}}\cmidrule(lr){{{2 + len(groups)}-{1 + 2 * len(groups)}}}",
             "Model & " + " & ".join(g for g, _ in groups) + " & " + " & ".join(g for g, _ in groups) + r" \\", r"\midrule"]
    nums["by_kind"] = {}
    for k, lab, owner in MODELS:
        df = data[k]
        if df is None:
            lines.append(rf"{lab} & \multicolumn{{{2 * len(groups)}}}{{c}}{{{GAP}~run pending ({owner})}} \\")
            continue
        cells = []
        for syn in (False, True):
            g = df[df["synthetic"] == syn]
            for gname, cs in groups:
                v = g[g["condition"].isin(cs)]["old"].mean()
                nums["by_kind"].setdefault(k, {})[f"{'synthetic' if syn else 'real'}/{gname}"] = v
                cells.append(f2(v))
        lines.append(rf"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "main_by_kind.tex").write_text("\n".join(lines) + "\n")

    # Hypothesis contrasts (paired item bootstrap)
    contrasts = [
        ("Any docs $-$ no docs, real items", DOCS, ["no_docs"], False),
        ("Any docs $-$ no docs, synthetic items", DOCS, ["no_docs"], True),
        ("Release note $-$ full docs", ["changelog_top", "changelog_bottom"], ["full_docs_top", "full_docs_bottom"], None),
        ("Docs + warning $-$ full docs", ["docs_warning_top", "docs_warning_bottom"], ["full_docs_top", "full_docs_bottom"], None),
        ("Bottom $-$ top (unpadded)", ["full_docs_bottom", "changelog_bottom", "docs_warning_bottom"],
         ["full_docs_top", "changelog_top", "docs_warning_top"], None),
        ("Padded $-$ unpadded full docs", ["full_docs_padded_top", "full_docs_padded_bottom"], ["full_docs_top", "full_docs_bottom"], None),
    ]
    lines = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule",
             rf"Contrast in old-API rate & {head} \\", r"\midrule"]
    nums["contrasts"] = {}
    for name, a, b, syn in contrasts:
        cells = []
        for k, _, _ in MODELS:
            df = data[k]
            if df is None:
                cells.append(GAP)
                continue
            if syn is not None:
                df = df[df["synthetic"] == syn]
            items = sorted(df["item_id"].unique())
            old, den = counts(df, "old", items)
            d = diff_ci(old, den, boot_weights(len(items)), a, b)
            nums["contrasts"].setdefault(name, {})[k] = d
            cells.append(sdiff(*d))
        lines.append(rf"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "contrasts.tex").write_text("\n".join(lines) + "\n")

    # Prior strength (no docs) and its link to docs adherence
    lines = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule",
             rf"No-docs measure & {head} \\", r"\midrule"]
    rows = {"real": [], "after": [], "syn": [], "elicit": [], "rho": [], "rho_real": [], "rho_syn": [], "lo_rho": []}
    nums["prior"] = {}
    for k, _, _ in MODELS:
        df = data[k]
        if df is None:
            for r in rows.values():
                r.append(GAP)
            continue
        nd = df[df["condition"] == "no_docs"]
        real, syn = nd[~nd["synthetic"]], nd[nd["synthetic"]]
        after = real[real["cutoff_bucket"] == "after"]
        pr = pd.read_csv(RUNS / k / "prior.csv")
        el = pr.loc[pr["kind"] != "synthetic", "elicit_rate"].mean()
        # per item: prior strength (no-docs old rate) vs old rate with docs, all 8 conditions pooled
        per = (df.assign(phase=np.where(df["condition"] == "no_docs", "no_docs", "docs"))
                 .groupby(["item_id", "phase"])["old"].mean().unstack())
        x, y = per["no_docs"].to_numpy(), per["docs"].to_numpy()
        rho = spearmanr(x, y).statistic
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(x), len(x))
            if np.ptp(x[i]) and np.ptp(y[i]):
                bs.append(spearmanr(x[i], y[i]).statistic)
        rlo, rhi = np.percentile(bs, [2.5, 97.5])
        synset = set(df.loc[df["synthetic"], "item_id"])
        ps = per[per.index.isin(synset)]
        rho_s = spearmanr(ps["no_docs"], ps["docs"]).statistic
        pr_ = per[~per.index.isin(synset)]
        rho_r = spearmanr(pr_["no_docs"], pr_["docs"]).statistic
        lo_col = ""
        if "logodds_sum" in pr and pr["logodds_sum"].notna().any():
            q = pr.dropna(subset=["logodds_sum", "prior_old_rate"])
            lo_col = f"{spearmanr(q['logodds_sum'], q['prior_old_rate']).statistic:.2f}"
        nums["prior"][k] = {"real": real["old"].mean(), "after": after["old"].mean(),
                            "synthetic": syn["old"].mean(), "elicit_real": el, "rho": (rho, rlo, rhi),
                            "rho_synthetic": rho_s, "rho_real": rho_r, "rho_logodds_vs_rate": lo_col or None}
        rows["real"].append(f2(real["old"].mean()))
        rows["after"].append(f2(after["old"].mean()))
        rows["syn"].append(f2(syn["old"].mean()))
        rows["elicit"].append(f2(el))
        rows["rho"].append(rf"{rho:.2f} \ci{{{rlo:.2f}}}{{{rhi:.2f}}}")
        rows["rho_syn"].append("n/a" if np.isnan(rho_s) else f2(rho_s))
        rows["rho_real"].append("n/a" if np.isnan(rho_r) else f2(rho_r))
        rows["lo_rho"].append(lo_col or r"n/a")
    for label, key in [("Old-API rate, real items", "real"), (r"\quad of which \emph{after}-bucket items", "after"),
                       ("Old-name rate, synthetic items", "syn"), ("Elicitation (either API used), real", "elicit"),
                       (r"Spearman $\rho$: prior vs.\ old rate with docs", "rho"),
                       (r"\quad real items only", "rho_real"),
                       (r"\quad synthetic items only", "rho_syn"),
                       (r"Spearman $\rho$: log-odds vs.\ old-API rate", "lo_rho")]:
        lines.append(rf"{label} & " + " & ".join(rows[key]) + r" \\")
        if key in ("elicit",):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "prior.tex").write_text("\n".join(lines) + "\n")

    # Visibility of old-API use: no docs vs. all docs conditions
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Model & Prompt & Old API & Hidden & Caught by tests & Hard crash \\", r"\midrule"]
    nums["visibility"] = {}
    for k, lab, _ in MODELS:
        df = data[k]
        if df is None:
            lines.append(rf"{lab} & \multicolumn{{5}}{{c}}{{{GAP}~run pending (Varun)}} \\")
            continue
        for name, sel in [("No docs", df["condition"] == "no_docs"), ("All docs", df["condition"] != "no_docs")]:
            g = df[sel]
            v = [g["old"].mean(), g["hidden"].mean(), g["caught"].mean(), g["hard"].mean()]
            nums["visibility"].setdefault(k, {})[name] = v
            lines.append(rf"{lab if name == 'No docs' else ''} & {name} & " + " & ".join(f2(x) for x in v) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "visibility.tex").write_text("\n".join(lines) + "\n")

    # Log-odds shift (self-hosted models only)
    from stale_api.analysis import logodds_shift

    lp_files = [p for k, _, _ in MODELS for p in sorted((RUNS / k).glob("logprob_*.csv"))]
    sh = logodds_shift(pd.concat([pd.read_csv(p) for p in lp_files], ignore_index=True))[1]
    fam = {"Full docs": ["full_docs_top", "full_docs_bottom"], "Release note": ["changelog_top", "changelog_bottom"],
           "Docs + warning": ["docs_warning_top", "docs_warning_bottom"], "Padded docs": ["full_docs_padded_top", "full_docs_padded_bottom"]}
    lmods = [(k, lab) for k, lab, _ in MODELS if k in set(sh["model"])]
    lines = [r"\begin{tabular}{l" + "cc" * len(lmods) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{lab}}}}}" for _, lab in lmods) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(lmods))),
             "Docs condition & " + " & ".join(["Real", "Synthetic"] * len(lmods)) + r" \\", r"\midrule"]
    base_cells = []
    for k, _ in lmods:
        for kind in ("real", "synthetic"):
            s = sh[(sh["model"] == k) & (sh["kind"] == kind)]
            base_cells.append(f"${s['mean_logodds_no_docs'].iloc[0]:+.1f}$")
    lines.append(r"Log-odds with no docs & " + " & ".join(base_cells) + r" \\")
    lines.append(r"\midrule")
    nums["logodds"] = {}
    for f, cs in fam.items():
        cells = []
        for k, _ in lmods:
            for kind in ("real", "synthetic"):
                s = sh[(sh["model"] == k) & (sh["kind"] == kind) & (sh["condition"].isin(cs))]
                cells.append(f"${s['mean_shift'].mean():+.1f}$ ({s['share_prefer_new'].mean() * 100:.0f}\\%)")
                nums["logodds"].setdefault(k, {}).setdefault(kind, {})[f] = (s["mean_shift"].mean(), s["share_prefer_new"].mean())
        lines.append(rf"{f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "logodds.tex").write_text("\n".join(lines) + "\n")

    # Figure: old-API rate by condition, one row per condition
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.4), sharey=True)
    ypos = {c: i for i, c in enumerate(reversed(CONDS))}
    off = np.linspace(-0.24, 0.24, len(have)) if len(have) > 1 else [0.0]
    for ax, syn, title in zip(axes, (False, True), ("Real items (21)", "Synthetic items (20)")):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=7, length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for (k, lab), o, color in zip(have, off, SLOT):
            df = data[k][data[k]["synthetic"] == syn]
            items = sorted(df["item_id"].unique())
            old, den = counts(df, "old", items)
            w = boot_weights(len(items))
            est = [rate_ci(old, den, w, [c])[:3] for c in CONDS]
            ys = [ypos[c] + o for c in CONDS]
            ax.hlines(ys, [e[1] for e in est], [e[2] for e in est], color=color, linewidth=1.5, alpha=0.5, zorder=2)
            ax.scatter([e[0] for e in est], ys, s=22, color=color, edgecolor="white", linewidth=0.7, zorder=3, label=lab)
        ax.axhline(ypos["no_docs"] - 0.5, color=AXIS, linewidth=0.8)
        ax.set_xlim(-0.02, 1.0)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axes[0].set_yticks(list(ypos.values()), [COND_LABEL[c] for c in ypos])
    fig.subplots_adjust(left=0.235, right=0.965, bottom=0.14, top=0.86, wspace=0.08)
    fig.supxlabel("Share of samples using the old API (95% item-bootstrap CI)", fontsize=7.5, color=INK2, x=0.61, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    # centered on the figure, not the plots, so five model names still fit across the top
    fig.legend(handles, labels, frameon=False, fontsize=7.5, ncol=len(have), loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.9)
    fig.savefig(FIGURES / "fig_condition_rates.pdf")
    fig.savefig(FIGURES / "fig_condition_rates.png", dpi=200)
    plt.close(fig)

    fig_prior(data, MODELS)
    (OUT / "numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    print("models with data:", [lab for _, lab in have])
    for k, m in rates.items():
        print(k, {c: round(m["rate"][c][0], 2) for c in CONDS}, "docs pooled", tuple(round(x, 2) for x in m["rate"]["docs_pooled"]))
    for name, d in nums["contrasts"].items():
        print(name, {k: tuple(round(x, 3) for x in v) for k, v in d.items()})
    for k, p in nums["prior"].items():
        print(k, {a: (tuple(round(x, 2) for x in b) if isinstance(b, tuple) else (round(b, 3) if isinstance(b, float) else b)) for a, b in p.items()})
    for k, v in nums["visibility"].items():
        print(k, {a: [round(x, 3) for x in b] for a, b in v.items()})


if __name__ == "__main__":
    main()
