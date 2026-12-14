# Step 6.2 confirmatory test: mean shrinkage m0 = 5 vs m0 = 0 (pre-registered in configs/phase6.json)

Paired on identical clips and calibration draws; speaker-level bootstrap CI (2000) and permutation p (5000).

| corpus | system | k | macro-F1 m0=0 | macro-F1 m0=5 | Δ [95% CI] | p | p Holm (H1) | role |
|---|---|---|---|---|---|---|---|---|
| cafe | svm | 2 | 0.450 | 0.481 | +0.031 [-0.011, +0.077] | 0.2573 | 0.2573 | H1 |
| cafe | svm | 5 | 0.513 | 0.510 | -0.003 [-0.034, +0.032] | 0.8964 | nan |  |
| cafe | svm | 10 | 0.544 | 0.529 | -0.015 [-0.041, +0.012] | 0.2927 | nan |  |
| cafe | svm | 20 | 0.555 | 0.546 | -0.009 [-0.026, +0.011] | 0.3335 | nan | H2 |
| cafe | wavlm-base_plus | 2 | 0.625 | 0.676 | +0.051 [+0.016, +0.091] | 0.0184 | 0.0368 | H1 |
| cafe | wavlm-base_plus | 5 | 0.657 | 0.693 | +0.036 [+0.004, +0.068] | 0.0630 | nan |  |
| cafe | wavlm-base_plus | 10 | 0.730 | 0.730 | +0.001 [-0.030, +0.027] | 0.9848 | nan |  |
| cafe | wavlm-base_plus | 20 | 0.752 | 0.745 | -0.006 [-0.020, +0.012] | 0.5055 | nan | H2 |
| subesco | svm | 2 | 0.542 | 0.625 | +0.083 [+0.065, +0.103] | 0.0002 | 0.0012 | H1 |
| subesco | svm | 5 | 0.622 | 0.637 | +0.015 [-0.001, +0.031] | 0.1020 | nan |  |
| subesco | svm | 10 | 0.641 | 0.649 | +0.008 [-0.003, +0.020] | 0.1754 | nan |  |
| subesco | svm | 20 | 0.652 | 0.657 | +0.005 [-0.003, +0.014] | 0.2480 | nan | H2 |
| subesco | wavlm-base_plus | 2 | 0.683 | 0.785 | +0.102 [+0.075, +0.131] | 0.0002 | 0.0012 | H1 |
| subesco | wavlm-base_plus | 5 | 0.792 | 0.808 | +0.016 [-0.000, +0.031] | 0.0660 | nan |  |
| subesco | wavlm-base_plus | 10 | 0.815 | 0.817 | +0.002 [-0.013, +0.015] | 0.8004 | nan |  |
| subesco | wavlm-base_plus | 20 | 0.841 | 0.837 | -0.004 [-0.012, +0.003] | 0.2809 | nan | H2 |
| emozionalmente | svm | 5 | 0.516 | 0.539 | +0.023 [+0.008, +0.037] | 0.0030 | 0.0090 | H1 |
| emozionalmente | svm | 10 | 0.535 | 0.556 | +0.021 [+0.009, +0.033] | 0.0006 | nan | H2 |
| emozionalmente | wavlm-base_plus | 5 | 0.792 | 0.825 | +0.033 [+0.021, +0.044] | 0.0002 | 0.0012 | H1 |
| emozionalmente | wavlm-base_plus | 10 | 0.816 | 0.833 | +0.017 [+0.009, +0.024] | 0.0002 | nan | H2 |
