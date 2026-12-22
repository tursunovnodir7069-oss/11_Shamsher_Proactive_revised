# Supplementary Material S1

**Paper:** A Composite Road Safety Priority Index with Safe System Classes: A Monte Carlo Comparison with Crash-Based and Empirical Bayes Screening

**Authors:** Shamshir Shamsher, Abdusalom Aliev, Ilyos Alimov and Marufjon Akhmedov

Submitted to the International Conference on Applied Innovations in IT (ICAIIT).

Python implementation of the Road Safety Risk Priority Index evaluation: data-generating process with five risk-generating models, empirical Bayes screening with exposure-only and full-covariate safety performance functions, normalisation, Safe System classes, hit-rate metrics, sensitivity and stability checks, and the result files of Tables 2-4 (200 replications per scenario, seed 2026).

## Contents and how to run

The full list of files, what each one reproduces and the run commands are in [README.txt](README.txt) (also reproduced below).

```text
Supplementary Material S1
Paper:   A Composite Road Safety Priority Index with Safe System Classes: A Monte Carlo Comparison with Crash-Based and Empirical Bayes Screening
Authors: Shamshir Shamsher, Abdusalom Aliev, Ilyos Alimov and Marufjon Akhmedov
Submitted to the International Conference on Applied Innovations in IT (ICAIIT).

Contents and what each file reproduces
  p11_sim.py           Sect. 4.1-4.2 and Algorithm 1: data-generating process (generators G0, G1, G2, G3 and C1),
                       empirical Bayes screening with exposure-only and full-covariate safety performance functions,
                       direction-aware normalisation, RSRPI, baselines, Safe System classes and hit-rate metrics
  p11_run_all.py       Sect. 4.3, Table 2 (base generator, T = 1 and 3 years, r_s = 0.3/0.6/0.8) and
                       Table 3 (robustness to the generator); writes p11_results_a.json
  p11_run_t6.py        Sect. 4.4 and Table 4 (noise, missing conflicts, TTC/PET thresholds, EPDO weights, random weights,
                       classes and override, new sites and outlier with min-max vs fixed bounds); writes p11_results_t6.json
  p11_results_a.json, p11_results_t6.json   outputs of the two run scripts
200 replications per scenario, seed 2026.
Run:  python3 p11_run_all.py ; python3 p11_run_t6.py   (each takes several minutes)

Added in version 1.1.0 (round-4 revision)
  p11_reimpl.py        independent re-implementation (RI) of Sects. 4.1-4.3 with the conflict-inclusive EB baseline EB+C
                       (speeding share, conflict rate, severe-conflict share, TTC5, PET15): RI rows of Table 2 and last column
                       of Table 3; 1,000 replications per scenario, seed 2026. "EB+C partial" omits SCR and PET15.
  p11_results_reimpl.txt   its output.   Run:  python3 p11_reimpl.py   (about 6 minutes)
Differences from p11_sim.py: severe conflicts by TTC or PET (p11_sim.py: TTC only); equal weights of pedestrian volume and
crossing length in z_V; SD 0.4 of u in G3 (p11_sim.py: 0.25); fatal share limited to 1 (p11_sim.py: 0.5).

Requirements: Python 3.10 or later and the packages in requirements.txt
(tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, statsmodels 0.15).
Section, table and equation numbers refer to the revised version of the paper.

License: code under the MIT License, data files under CC BY 4.0 (see LICENSE).
Please cite the paper and this record (DOI on the Zenodo page).
```

## License

Code (`*.py`) is released under the MIT License; data files (`*.csv`, `*.json`) under CC BY 4.0. See [LICENSE](LICENSE).

## How to cite

Please cite the paper and the archived version of this repository on Zenodo (DOI shown on the Zenodo record).
