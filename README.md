# OPF Control-Variable Selection (SHAP)

[![Live Dashboard Preview](https://img.shields.io/badge/📊_Explore_Interactive_Dashboard-Click_Here-blue?style=for-the-badge)](https://MohamedAbuella.github.io/opf-shap-control-selection/)

Interactive dashboard and Python code that use Shapley values (SHAP) to select the most effective control variables for Optimal Power Flow (OPF). This is a SHAP-based variant of the workflow in the preprint
**"Selection of Most Effective Control Variables for Solving Optimal Power Flow Using Sensitivity Analysis in Particle Swarm Algorithm"**
(M. Abuella and C. J. Hatziadoniu, [arXiv:1601.04150](https://arxiv.org/abs/1601.04150)).

**Repository:** https://github.com/MohamedAbuella/opf-shap-control-selection

**Original version (Sensitivity + PSO):** https://github.com/MohamedAbuella/opf-control-variable-selection

## The idea

An OPF has many control variables (generator powers and voltages, transformer taps, shunt VAR banks), and optimising all of them is costly. The preprint ranks the controls by a voltage sensitivity analysis and lets PSO search only the top-ranked ones. This repository replaces the ranking step with **SHAP**: a surrogate model learns how the controls drive the violations and the generation cost, and Shapley values attribute each outcome to individual controls. The top-ranked controls are then given to a standard OPF solver (SLSQP), and the result is compared with a sensitivity-ranked set, a random set and the full control set.

## What is in this repository

| File | Purpose |
|---|---|
| `index.html` | The dashboard (results embedded, opens in any browser) |
| `opf_study.py` | Full study: network, sampling, SHAP ranking, OPF solves, comparison runs, dashboard build |
| `dashboard_template.html` | Dashboard template that `opf_study.py` fills with results |
| `results.json` | Raw results from the last run |

## Dashboard tabs

- **Overview:** an auto-written finding, the load-bus voltage profile before and after, and cost by control set.
- **SHAP importance:** mean |SHAP| share per control (combined, violation or cost target) and a SHAP summary plot of the top 12 controls.
- **OPF runs:** violation index per solver iteration, a results table and the pandapower interior-point reference cost.
- **SHAP vs sensitivity:** the two rankings side by side, and cost and violations at equal k.
- **Method:** a short description of the approach.

A load-level switch (283.4, 340.1 and 396.8 MW) sits above the tabs.

## Quick start

View the dashboard: open `index.html` (needs internet once to load Chart.js), or visit the [live dashboard](https://MohamedAbuella.github.io/opf-shap-control-selection/).

Re-run the study:

```bash
git clone https://github.com/MohamedAbuella/opf-shap-control-selection.git
cd opf-shap-control-selection
pip install pandapower numpy scipy scikit-learn shap
python opf_study.py
```

This writes `results.json` and `dashboard.html`. Rename `dashboard.html` to `index.html` to publish it. A full run takes roughly 5 to 10 minutes. Random seeds are fixed, so results are reproducible; small numerical differences (for example in surrogate R²) can appear between library versions.

## Methodology

- **Network:** IEEE 30-bus (MATPOWER case30 via pandapower), using the preprint's generator costs, limits and line MVA ratings (Tables VI-VIII).
- **Control variables (24):** 5 generator real powers, 6 generator voltages, 4 transformer taps (6-9, 6-10, 4-12, 28-27) and 9 shunt VAR banks (0-5 MVAr). Taps are treated as continuous.
- **Sampling:** 512 Sobol points spread over the full range of all controls. Each point is evaluated with an AC power flow, giving a violation index (load-bus voltage 0.95-1.10 pu, line ratings, generator Q, slack P) and the generation cost.
- **Surrogate and SHAP:** a gradient-boosting model is trained for each outcome and TreeSHAP gives per-control contributions. Importance is the mean |SHAP|; the combined score averages the violation and cost shares. All 24 controls are ranked, including the generator powers.
- **OPF solver:** SLSQP minimises generation cost subject to the same limits, with only the top-k controls free (k = 4, 8, 12). The other controls stay at their start values. The start point has generator voltages at 1.0 pu, which creates the violations.
- **Comparison:** SHAP top-k vs sensitivity top-k (finite-difference voltage sensitivity) vs random-k vs all controls, at three load levels. A pandapower interior-point OPF is shown as a reference cost.

## Results (last run)

Cost in $/h and number of constraint violations remaining after the solve.

| Load | Start violations | SHAP top-4 | SHAP top-8 | SHAP top-12 | Sensitivity top-8 | Random-8 | All controls |
|---|---|---|---|---|---|---|---|
| 283.4 MW | 3 | 4 viol, 939.2 | 0 viol, 800.8 | 0 viol, 799.4 | 0 viol, 901.5 | 2 viol | 0 viol, 799.0 |
| 340.1 MW | 15 | 0 viol, 1032.6 | 0 viol, 1015.9 | 0 viol, 1013.7 | 0 viol, 1085.8 | 7 viol | 0 viol, 1012.7 |
| 396.8 MW | 20 | 13 viol | 5 viol | 0 viol, 1262.7 | 2 viol | 11 viol | 0 viol, 1260.4 |

- With 8 of 24 controls, the SHAP-selected set reached about 0.2-0.3% of the all-controls cost at 283.4 and 340.1 MW, using far fewer power flows.
- At 396.8 MW the SHAP top-4 and top-8 sets left violations, and top-12 was the first to clear them.
- Sensitivity-ranked sets mostly cleared the violations but stayed 70-100 $/h above the optimum at 283.4 and 340.1 MW. The sensitivity ranking only targets voltages, so it favours taps and voltages over the generator powers that drive cost.
- Random sets of the same size usually left violations.

## Notes and limitations

- SHAP explains the surrogate model, not the OPF directly. The violation surrogate is only moderately accurate (hold-out R² 0.44 to 0.75, against about 0.89 for cost), so check the R² shown in the dashboard.
- SLSQP is limited to 40 iterations. Some of the larger sets (including all controls) stop at that limit, so the largest-k comparisons are approximate.
- Each configuration is solved once with fixed seeds. Repeating with several seeds would give a fairer comparison with random sets.
- The sensitivity ranking only measures voltage effects, while SHAP also sees cost, so part of SHAP's cost advantage comes from the generator powers being ranked. The preprint always includes the generator powers in the PSO search.
- SHAP importance is global over the sampled range of controls, while the sensitivity ranking is local to the start point.

## Relation to the preprint

Numbers will not match the preprint. This version uses SHAP instead of sensitivity analysis for selection, SLSQP instead of PSO for the OPF, scaled loads instead of the preprint's loading cases, and pandapower's transformer model.

## Citation

If you use the underlying approach, please cite the preprint:

M. Abuella and C. J. Hatziadoniu, "Selection of Most Effective Control Variables for  
Solving Optimal Power Flow Using Sensitivity Analysis in Particle Swarm Algorithm,"  
[arXiv:1601.04150](https://arxiv.org/abs/1601.04150), 2016.

## License

Released under the MIT License.

## Author

Mohamed Abuella - [GitHub](https://github.com/MohamedAbuella)
