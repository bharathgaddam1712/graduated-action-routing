"""Regenerate the TIME manuscript figure and tabular files from aggregate CSVs."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/final_20261218"
PAPER = ROOT / "paper/overleaf_time2027"
NAMES = {"entropy_2.0": "Entropy", "query": "Query", "step_1": "K1", "always_large": "8B"}
COLORS = ["#1b648e", "#b66b25", "#248451", "#7d527f"]


def read(name):
    with (RESULTS / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def matched(rows, dataset, policy, mode):
    return next(row for row in rows if row["dataset"] == dataset and row["policy"] == policy and row["mode"] == mode)


def main():
    plt.rcParams["pdf.fonttype"] = 42
    rows = read("v2_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
    for ax, dataset in zip(axes, ("hotpotqa", "musique")):
        for (policy, label), color in zip(NAMES.items(), COLORS):
            a, b = [matched(rows, dataset, policy, mode) for mode in ("strict", "first")]
            x, y = [float(r["seconds"]) for r in (a,b)], [100*float(r["em"]) for r in (a,b)]
            ax.annotate("", xy=(x[1],y[1]), xytext=(x[0],y[0]), arrowprops=dict(arrowstyle="->",color=color,lw=1.4))
            for row, marker in [(a,"o"),(b,"s")]:
                em = 100*float(row["em"])
                ax.errorbar(float(row["seconds"]),em,yerr=[[em-100*float(row["em_lo"])],[100*float(row["em_hi"])-em]],fmt=marker,color=color,markerfacecolor="white" if marker=="o" else color,capsize=2,label=label if marker=="s" else None)
        ax.set(title="HotpotQA" if dataset=="hotpotqa" else "MuSiQue",xlabel="Mean episode latency (s)",ylabel="Exact match (%)")
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(1.1, 1.11), frameon=False)
    fig.savefig(PAPER / "format_sensitivity.pdf")
    plt.close(fig)
    strict = [r"\begin{tabular}{llrrrr}",r"\toprule Data & Policy & EM (\%) & s & J & 8B (\%) \\",r"\midrule"]
    for r in read("v1_results.csv"):
        strict.append(f"{'Hotpot' if r['dataset']=='hotpotqa' else 'MuSiQue'} & {NAMES[r['policy']]} & {100*float(r['em']):.1f} & {float(r['seconds']):.2f} & {float(r['joules']):.0f} & {100*float(r['large_share']):.1f} "+r"\\")
    sensitivity = [r"\begin{tabular}{llrrr}",r"\toprule Data & Policy & EM (\%) & s & J \\",r"\midrule"]
    for a in rows:
        if a["mode"] != "strict":
            continue
        b = matched(rows, a["dataset"], a["policy"], "first")
        def pair(key, scale, fmt):
            return format(scale*float(a[key]),fmt) + r"$\to$" + format(scale*float(b[key]),fmt)
        sensitivity.append(f"{'Hotpot' if a['dataset']=='hotpotqa' else 'MuSiQue'} & {NAMES[a['policy']]} & {pair('em',100,'.1f')} & {pair('seconds',1,'.2f')} & {pair('joules',1,'.0f')} "+r"\\")
    for path, table in [("strict_table.tex",strict),("sensitivity_table.tex",sensitivity)]:
        (PAPER/path).write_text("\n".join([*table,r"\bottomrule",r"\end{tabular}"])+"\n",encoding="utf8")


if __name__=="__main__":
    main()
