"""Regenerate TIME long-paper diagnostics from the paired and full-run reports."""
from plot_final_results import PAPER, NAMES, read, plt


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    rows = read("v2_paired_changes.csv")
    assert len(rows) == 8 and all(r["A"] == "first" and r["B"] == "strict" for r in rows)
    lines = [r"\begin{tabular}{llrrrll}", r"\toprule",
             r"Dataset & Policy & Gains & Losses & Adjusted $p$ & $\Delta$ latency, s [95\% CI] & $\Delta$ energy, J [95\% CI] \\", r"\midrule"]
    for r in rows:
        ds = "HotpotQA" if r["dataset"] == "hotpotqa" else "MuSiQue"
        def delta(metric, digits):
            x, lo, hi = (float(r[metric+"_A_minus_B"+k]) for k in ("", "_lo", "_hi"))
            return f"${x:.{digits}f}$ [${lo:.{digits}f}, {hi:.{digits}f}$]"
        prob = float(r["holm"])
        adjusted = "$<0.001$" if prob < .001 else f"{prob:.3f}"
        lines.append(f"{ds} & {NAMES[r['policy']]} & {r['wins_A']} & {r['wins_B']} & "
                     f"{adjusted} & {delta('seconds',2)} & {delta('joules',0)} " + r"\\")
    (PAPER/"paired_table.tex").write_text("\n".join(
        lines + [r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
    labels = [("HotpotQA" if r["dataset"] == "hotpotqa" else "MuSiQue") +
              " / " + NAMES[r["policy"]] for r in rows]
    assert len(set(labels)) == 8
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.65), sharey=True, layout="constrained")
    for ax, stem, name in zip(axes, ["first_invalid", "unfinished", "em_A_minus_B"],
                              ["Invalid first step", "No final answer", "Exact match"]):
        ax.axvline(0, color="#434957", lw=.8)
        ax.axhline(3.5, color=".78", lw=.7)
        for i, r in enumerate(rows):
            mid, lo, hi = [100*float(r[stem+s]) for s in
                           ("" if stem.startswith("em") else "_diff", "_lo", "_hi")]
            ax.errorbar(mid, i, xerr=[[mid-lo], [hi-mid]], fmt="o" if i < 4 else "s",
                        color="#185578" if i < 4 else "#993f18", ms=4, capsize=2)
        ax.set(title=name, xlabel="Change (pp)", yticks=range(8), yticklabels=labels)
        ax.grid(axis="x", alpha=.15)
    axes[0].invert_yaxis()
    fig.savefig(PAPER/"protocol_diagnostics.pdf")
    plt.close(fig)

    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Data & Policy & Steps & Tokens & P95 s & s/EM & kJ/EM \\", r"\midrule"]
    for r in read("v1_results.csv"):
        ds = "Hotpot" if r["dataset"] == "hotpotqa" else "MuSiQue"
        lines.append(f"{ds} & {NAMES[r['policy']]} & {float(r['steps']):.2f} & "
                     f"{float(r['output_tokens']):.0f} & {float(r['p95_s']):.1f} & "
                     f"{float(r['seconds_per_correct']):.1f} & "
                     f"{float(r['joules_per_correct'])/1000:.2f} " + r"\\")
    (PAPER/"cost_table.tex").write_text("\n".join(
        lines + [r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")


if __name__ == "__main__":
    main()
