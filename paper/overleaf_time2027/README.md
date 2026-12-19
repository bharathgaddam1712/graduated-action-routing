# TIME 2027 long paper

In Overleaf, choose New Project → Upload Project and select the source ZIP. Set main.tex as the main document. Use XeLaTeX and BibTeX with the standard acmart package. Recompile from scratch after changing references. The review class enables anonymous authors and line numbers.

Edit the introduction, core methods, results, discussion and disclosure in main.tex. Separate sources hold related work, measurement, statistical methods, trace analysis and the reproduction appendix. The four input tables and two PDF figures are generated from aggregate reports. Keep all files together at the project root.

For local builds use `tectonic main.tex`. To regenerate the numeric assets in the full repository run `python scripts/plot_final_results.py` followed by `python scripts/plot_protocol_diagnostics.py` with the analysis dependencies.

Submit a single anonymous PDF after the author team verifies the claims, annotations, disclosures and current venue requirements. The source archive is for editing. TIME permits eight content pages and twelve pages overall.
