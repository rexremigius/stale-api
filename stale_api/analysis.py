"""Tables and figures from harness output + prior-strength CSVs.

    python -m stale_api analyze --evals results/eval/*.jsonl --prior results/prior/*.csv --out-dir results/analysis

Definitions (also in docs/IMPLEMENTATION.md §5):
  adherence     share of samples with code that use NO old API (static or
                runtime). Under the no-docs baseline, 1 - adherence = prior strength.
  pass_rate     share of samples whose tests pass.
  hidden_rate   share of samples that use the old API and still pass
                (failure_mode silent_old_pass): unit tests alone count these as successes.
  silent_rate   share of samples where the old API ran without raising (hidden + wrong result + unrelated crash later).
  hard_rate     share of samples where the old API itself raised.
  logodds shift log-odds of the old call over the new one under a docs condition, minus the same
                under no docs (--logprobs: the per-condition `prior --logprob` CSVs). Negative =
                the docs moved the model toward the new call.

Outputs (CSV tables double as the data view for each figure):
  summary_by_model_condition.csv, visibility_by_bucket.csv, item_adherence.csv,
  logodds_shift_by_item.csv and logodds_shift_summary.csv (with --logprobs),
  fig_adherence_vs_prior.{png,pdf}, fig_failure_modes.{png,pdf}, fig_logodds_vs_rate.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Palette: the dataviz reference categorical order (validated: first three
# slots pass all-pairs CVD checks for scatter; adjacent-pair checks for bars).
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BUCKETS = [("before", SLOT[0], "o"), ("near", SLOT[1], "s"), ("after", SLOT[2], "^"), ("synthetic", NEUTRAL, "D")]
MODE_GROUPS = [
    ("Pass, no old API", ["adherent_pass", "alternative_pass"], SLOT[0]),
    ("Old API, silent, tests pass", ["silent_old_pass"], SLOT[1]),
    ("Old API, silent, tests fail", ["silent_old_wrong", "old_other_crash"], SLOT[2]),
    ("Old API, hard crash", ["hard_crash_old"], SLOT[3]),
    ("Other failure, no old API", ["new_api_fail", "unrelated_fail"], SLOT[4]),
    ("No runnable code", ["syntax_error", "timeout", "no_code", "harness_error"], NEUTRAL),
]


def _load(evals: list[str], priors: list[str]):
    import pandas as pd

    rows = []
    for p in evals:
        with open(p, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    df = pd.DataFrame(rows)
    for col, default in (("model", "unknown"), ("condition", "unknown"), ("cutoff_bucket", None)):
        if col not in df:
            df[col] = default
    df["has_code"] = df["exec_status"] != "no_code"
    pr = pd.concat([pd.read_csv(p) for p in priors], ignore_index=True) if priors else pd.DataFrame()
    return df, pr


def _rates(g):
    import pandas as pd

    coded = g[g["has_code"]]
    n = len(coded)
    fm = coded["failure_mode"]
    uses_old = coded["uses_old"].astype(bool)
    silent = coded["old_api_outcome"].isin(["silent_pass", "silent_wrong", "silent_other"])
    return pd.Series({
        "n": len(g),
        "n_with_code": n,
        "adherence": 1 - uses_old.mean() if n else float("nan"),
        "pass_rate": coded["passed"].mean() if n else float("nan"),
        "hidden_rate": (fm == "silent_old_pass").mean() if n else float("nan"),
        "silent_rate": silent.mean() if n else float("nan"),
        "hard_rate": (coded["old_api_outcome"] == "hard_crash").mean() if n else float("nan"),
        "hybrid_rate": (coded["api_label"] == "hybrid").mean() if n else float("nan"),
        "warned_share_of_silent": coded.loc[silent, "warned"].mean() if silent.any() else float("nan"),
        "unrun_rate": fm.isin(["syntax_error", "timeout", "harness_error"]).mean() if n else float("nan"),
    })


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, out: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")


def _jitter(s, amount: float = 0.02):
    """Deterministic jitter (hash of item id), applied only to points that share both rates exactly."""
    import hashlib

    import numpy as np

    key = s["prior_old_rate"].round(6).astype(str) + "|" + s["adherence"].round(6).astype(str)
    dup = key.duplicated(keep=False).to_numpy()
    h = np.array([int(hashlib.md5(str(i).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for i in s["item_id"]])
    ang = 2 * np.pi * h
    return np.where(dup, amount * np.cos(ang), 0.0), np.where(dup, amount * np.sin(ang), 0.0)


def logodds_shift(lp, baseline: str = "no_docs"):
    """Per item and docs condition: how far the docs move the log-odds of the old call over the new one.

    `lp` holds the per-condition `prior --logprob` rows (one per model, item, lp_condition).
    Returns (per_item, summary); summary is per model, condition and item kind (real / synthetic).
    """
    import pandas as pd

    cols = ["model", "item_id", "kind", "cutoff_bucket", "lp_condition", "logodds_sum", "logodds_first"]
    lp = lp[cols].dropna(subset=["logodds_sum"])
    base = lp[lp["lp_condition"] == baseline][["model", "item_id", "logodds_sum", "logodds_first"]]
    per = lp[lp["lp_condition"] != baseline].merge(base, on=["model", "item_id"], suffixes=("", "_no_docs"))
    per = per.rename(columns={"lp_condition": "condition"})
    per["shift_sum"] = per["logodds_sum"] - per["logodds_sum_no_docs"]
    per["shift_first"] = per["logodds_first"] - per["logodds_first_no_docs"]
    per["kind"] = per["kind"].where(per["kind"] == "synthetic", "real")
    summary = (per.groupby(["model", "condition", "kind"])
                  .apply(lambda g: pd.Series({
                      "n_items": len(g),
                      "mean_logodds_no_docs": g["logodds_sum_no_docs"].mean(),
                      "mean_logodds": g["logodds_sum"].mean(),
                      "mean_shift": g["shift_sum"].mean(),
                      "median_shift": g["shift_sum"].median(),
                      "share_toward_new": (g["shift_sum"] < 0).mean(),
                      "share_prefer_new": (g["logodds_sum"] < 0).mean(),
                      "mean_shift_first": g["shift_first"].mean(),
                  }), include_groups=False).reset_index())
    return per, summary


def fig_adherence_vs_prior(items, out: Path, baseline: str, order: list[str] | None = None) -> None:
    import matplotlib.pyplot as plt

    docs = items[items["condition"] != baseline]
    if docs.empty or docs["prior_old_rate"].isna().all():
        print("  skip fig_adherence_vs_prior: need prior_old_rate and at least one docs condition")
        return
    pooled = (docs.groupby(["model", "item_id", "cutoff_bucket"], dropna=False)
                  .apply(lambda g: (g["adherence"] * g["n_with_code"]).sum() / max(g["n_with_code"].sum(), 1), include_groups=False)
                  .rename("adherence").reset_index())
    pooled = pooled.merge(items[["model", "item_id", "prior_old_rate"]].drop_duplicates(), on=["model", "item_id"], how="left")
    models = [m for m in (order or []) if m in set(pooled["model"])] or list(dict.fromkeys(pooled["model"]))
    ncol = min(4, len(models))
    nrow = -(-len(models) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.0 * nrow), squeeze=False, sharex=True, sharey=True)
    for ax, m in zip(axes.flat, models):
        _style(ax)
        sub = pooled[pooled["model"] == m]
        ax.plot([0, 1], [1, 0], color=AXIS, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        for name, color, marker in BUCKETS:
            s = sub[sub["cutoff_bucket"].fillna("before") == name]
            if s.empty:
                continue
            face = "white" if name == "synthetic" else color
            jx, jy = _jitter(s)
            ax.scatter(s["prior_old_rate"] + jx, s["adherence"] + jy, s=46, marker=marker, facecolor=face, edgecolor=color if name == "synthetic" else "white",
                       linewidth=1.4 if name == "synthetic" else 1.0, label=name, zorder=3)
        ax.set_title(m, fontsize=9, color=INK, loc="left")
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Prior strength (old-API rate, no docs)", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Adherence with docs (no old API)", fontsize=8, color=INK2)
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    height = 3.0 * nrow
    fig.tight_layout(rect=(0, 0.45 / height, 1, 1 - 0.5 / height))
    fig.legend(handles, labels, title="Change relative to training cutoff", loc="upper center", ncol=len(labels), frameon=False,
               fontsize=8, title_fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.1 / height, "Dashed line: the adherence the no-docs baseline predicts (1 - prior). Points above it: the docs helped.\n"
             "Points with identical rates are jittered by up to 0.02 so none hide behind another.",
             ha="center", va="bottom", fontsize=7, color=INK2)
    _save(fig, out, "fig_adherence_vs_prior")
    plt.close(fig)


def fig_failure_modes(df, out: Path) -> None:
    import matplotlib.pyplot as plt

    coded = df[df["has_code"]]
    keys = list(dict.fromkeys(zip(coded["model"], coded["condition"])))
    if not keys:
        return
    fracs = []
    for m, c in keys:
        g = coded[(coded["model"] == m) & (coded["condition"] == c)]["failure_mode"]
        fracs.append([g.isin(modes).mean() for _, modes, _ in MODE_GROUPS])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(keys) + 1.3))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    y = list(range(len(keys)))[::-1]
    left = [0.0] * len(keys)
    for gi, (name, _, color) in enumerate(MODE_GROUPS):
        w = [f[gi] for f in fracs]
        ax.barh(y, w, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5, label=name)
        for yi, (l, wi) in enumerate(zip(left, w)):
            if wi >= 0.08:
                ink = "#0b0b0b" if color in (SLOT[3],) else "white"
                ax.text(l + wi / 2, y[yi], f"{wi:.0%}", ha="center", va="center", fontsize=7, color=ink)
        left = [l + wi for l, wi in zip(left, w)]
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m}  ·  {c}" for m, c in keys], fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of samples with code", fontsize=8, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18 if len(keys) > 3 else -0.35), ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout()
    _save(fig, out, "fig_failure_modes")
    plt.close(fig)


def fig_logodds(items, out: Path, baseline: str) -> None:
    import matplotlib.pyplot as plt

    if "logodds_sum" not in items or items["logodds_sum"].isna().all():
        print("  skip fig_logodds_vs_rate: no log-prob columns in the prior CSVs")
        return
    base = items[items["condition"] == baseline].dropna(subset=["logodds_sum", "prior_old_rate"])
    if base.empty:
        return
    models = list(dict.fromkeys(base["model"]))[:3]  # all-pairs scatter: 3 colours max; facet beyond that
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    _style(ax)
    ax.axvline(0, color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)))
    for m, color in zip(models, SLOT):
        s = base[base["model"] == m]
        ax.scatter(s["logodds_sum"], s["prior_old_rate"], s=46, color=color, edgecolor="white", linewidth=1.0, label=m, zorder=3)
    ax.set_xlabel("log p(old call) - log p(new call)", fontsize=8, color=INK2)
    ax.set_ylabel("Old-API rate, no docs", fontsize=8, color=INK2)
    if len(models) == 1:
        ax.set_title(models[0], fontsize=9, color=INK, loc="left")  # one series: the title names it, no legend box
    else:
        ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models))
    fig.tight_layout()
    _save(fig, out, "fig_logodds_vs_rate")
    plt.close(fig)


def main(a: argparse.Namespace) -> int:
    import pandas as pd

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, pr = _load(a.evals, a.prior)

    summary = df.groupby(["model", "condition"]).apply(_rates, include_groups=False).reset_index()
    summary.to_csv(out / "summary_by_model_condition.csv", index=False)

    old = df[df["has_code"] & df["uses_old"].astype(bool) & (df["old_api_outcome"] != "unrun")]
    if not old.empty:
        vis = (old.groupby(["model", "condition", "cutoff_bucket"], dropna=False)
                  .apply(lambda g: pd.Series({
                      "n_old": len(g),
                      "hidden_share": (g["old_api_outcome"] == "silent_pass").mean(),
                      "silent_share": g["old_api_outcome"].isin(["silent_pass", "silent_wrong", "silent_other"]).mean(),
                      "hard_share": (g["old_api_outcome"] == "hard_crash").mean(),
                      "warned_share": g["warned"].mean(),
                  }), include_groups=False).reset_index())
        vis.to_csv(out / "visibility_by_bucket.csv", index=False)

    items = df.groupby(["model", "condition", "item_id", "cutoff_bucket", "kind"], dropna=False).apply(_rates, include_groups=False).reset_index()
    if not pr.empty:
        keep = [c for c in ("model", "item_id", "prior_old_rate", "prior_old_ci_low", "prior_old_ci_high", "logodds_sum", "logodds_first") if c in pr]
        items = items.merge(pr[keep], on=["model", "item_id"], how="left")
    else:
        items["prior_old_rate"] = float("nan")
    items.to_csv(out / "item_adherence.csv", index=False)

    fig_adherence_vs_prior(items, out, a.baseline_condition, order=list(dict.fromkeys(df["model"])))
    fig_failure_modes(df, out)
    fig_logodds(items, out, a.baseline_condition)

    shift = None
    if getattr(a, "logprobs", None):
        lp = pd.concat([pd.read_csv(p) for p in a.logprobs], ignore_index=True)
        per, shift = logodds_shift(lp, a.baseline_condition)
        per.to_csv(out / "logodds_shift_by_item.csv", index=False)
        shift.to_csv(out / "logodds_shift_summary.csv", index=False)

    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print(summary.to_string(index=False))
        if shift is not None:
            print("\nlog-odds shift from the docs (negative = toward the new call):")
            print(shift.to_string(index=False))
    print(f"\nwrote tables and figures to {out}/")
    return 0
