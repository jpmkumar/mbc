# Paper E pilot summary (BUS-BRA only, development-internal)

Source: `papers/paper_e/results/pilot`; 10 seeds, folds [np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5)], 1875 images.

## Regime: roi

| arm | AUROC (ensemble) | AUROC seed mean | seed SD | AUPRC |
|---|---|---|---|---|
| H-RBF | 0.791 | 0.790 | 0.0020 | 0.620 |
| H-LIN | 0.786 | 0.786 | 0.0000 | 0.611 |
| H-QK | 0.771 | 0.769 | 0.0018 | 0.572 |
| H-FOURIER66 | 0.771 | 0.737 | 0.0112 | 0.581 |
| H-MLP | 0.769 | 0.765 | 0.0039 | 0.575 |
| H-VQC | 0.768 | 0.756 | 0.0074 | 0.569 |
| C-UNENT | 0.754 | 0.752 | 0.0031 | 0.554 |
| C-SCRAMBLE | 0.721 | 0.660 | 0.0366 | 0.514 |
| H-FOURIER | 0.699 | 0.699 | 0.0000 | 0.494 |
| C-SHUFFLE | 0.518 | 0.508 | 0.0303 | 0.336 |

Correlation of H-VQC and H-MLP ensemble probabilities: Pearson 0.978, Spearman 0.978

| contrast | ΔAUROC (all BUS-BRA) | 90% CI (patient bootstrap) | median 90% half-width at n=252 | 90th pct half-width |
|---|---|---|---|---|
| H-VQC − H-MLP | -0.0009 | [-0.0063, +0.0043] | 0.0133 | 0.0148 |
| H-VQC − H-FOURIER | +0.0687 | [+0.0478, +0.0887] | 0.0537 | 0.0584 |
| H-VQC − H-FOURIER66 | -0.0029 | [-0.0106, +0.0050] | 0.0199 | 0.0221 |
| H-VQC − H-LIN | -0.0181 | [-0.0284, -0.0087] | 0.0243 | 0.0263 |
| H-VQC − C-UNENT | +0.0139 | [+0.0077, +0.0198] | 0.0148 | 0.0165 |
| H-QK − H-RBF | -0.0202 | [-0.0297, -0.0112] | 0.0227 | 0.0252 |
| H-QK − H-VQC | +0.0033 | [-0.0021, +0.0088] | 0.0137 | 0.0156 |

Run time and early stopping:

```
             tasks  sec_mean  sec_total  best_epoch_median  hit_max_epochs
arm                                                                       
C-SCRAMBLE      50      57.6     2879.1               58.5               5
C-SHUFFLE       50      37.6     1879.9                3.5               0
C-UNENT         50      75.7     3786.3               31.5               0
H-FOURIER       50      27.5     1373.5                NaN               0
H-FOURIER66     50       4.3      215.3                NaN               0
H-LIN           50       4.0      201.3                NaN               0
H-MLP           50       6.4      320.7               86.5               9
H-QK            50       9.8      491.8                NaN               0
H-RBF           50       7.3      366.9                NaN               0
H-VQC           50      90.9     4546.6               42.0               0
```

## Regime: whole

| arm | AUROC (ensemble) | AUROC seed mean | seed SD | AUPRC |
|---|---|---|---|---|
| H-RBF | 0.706 | 0.704 | 0.0020 | 0.520 |
| H-LIN | 0.699 | 0.699 | 0.0000 | 0.514 |
| H-MLP | 0.697 | 0.692 | 0.0036 | 0.511 |
| C-UNENT | 0.693 | 0.690 | 0.0024 | 0.512 |
| H-QK | 0.692 | 0.690 | 0.0027 | 0.504 |
| H-VQC | 0.689 | 0.676 | 0.0086 | 0.496 |
| H-FOURIER66 | 0.685 | 0.655 | 0.0193 | 0.498 |
| C-SCRAMBLE | 0.665 | 0.617 | 0.0275 | 0.479 |
| H-FOURIER | 0.586 | 0.586 | 0.0000 | 0.403 |
| C-SHUFFLE | 0.506 | 0.501 | 0.0325 | 0.331 |

Correlation of H-VQC and H-MLP ensemble probabilities: Pearson 0.966, Spearman 0.968

| contrast | ΔAUROC (all BUS-BRA) | 90% CI (patient bootstrap) | median 90% half-width at n=252 | 90th pct half-width |
|---|---|---|---|---|
| H-VQC − H-MLP | -0.0077 | [-0.0139, -0.0013] | 0.0159 | 0.0177 |
| H-VQC − H-FOURIER | +0.1028 | [+0.0774, +0.1301] | 0.0641 | 0.0693 |
| H-VQC − H-FOURIER66 | +0.0046 | [-0.0050, +0.0142] | 0.0241 | 0.0261 |
| H-VQC − H-LIN | -0.0093 | [-0.0205, +0.0021] | 0.0262 | 0.0288 |
| H-VQC − C-UNENT | -0.0037 | [-0.0101, +0.0026] | 0.0163 | 0.0178 |
| H-QK − H-RBF | -0.0141 | [-0.0241, -0.0043] | 0.0218 | 0.0240 |
| H-QK − H-VQC | +0.0028 | [-0.0032, +0.0089] | 0.0149 | 0.0160 |

Run time and early stopping:

```
             tasks  sec_mean  sec_total  best_epoch_median  hit_max_epochs
arm                                                                       
C-SCRAMBLE      50      31.1     1554.3               13.0               1
C-SHUFFLE       50      36.1     1805.9                3.5               0
C-UNENT         50      45.2     2258.6               14.0               0
H-FOURIER       50      25.1     1253.0                NaN               0
H-FOURIER66     50       4.5      225.5                NaN               0
H-LIN           50       4.4      218.9                NaN               0
H-MLP           50       6.0      302.4               24.0               0
H-QK            50       8.1      406.6                NaN               0
H-RBF           50       6.9      344.0                NaN               0
H-VQC           50      64.7     3233.6               20.0               0
```

## Equivalence margin

Median 90% CI half-width of ΔAUROC(H-VQC − H-MLP) at BrEaST size: roi 0.0133, whole 0.0159
δ = max(0.03, 0.0159) rounded up to 0.005 = **0.030**
Within 0.06: BrEaST alone is adequate.
