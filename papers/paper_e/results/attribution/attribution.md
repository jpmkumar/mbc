# Paper E circuit attribution

Simulator check vs PennyLane: max |Δp| = 8.9e-08

## roi — layer groups

- busbra: seed-mean φ = [+0.1090, +0.0541, +0.0914, +0.0501]; Kendall's W = 0.12; deletion fidelity: top group drop 0.3559 vs others 0.2109; AUROC full 0.793, all neutralised 0.489
- breast: seed-mean φ = [+0.0837, +0.0598, +0.0641, +0.0473]; Kendall's W = 0.09; deletion fidelity: top group drop 0.2503 vs others 0.1747; AUROC full 0.714, all neutralised 0.460; Spearman ρ with BUS-BRA = 1.00
- busi: seed-mean φ = [+0.0665, +0.0499, +0.0526, +0.0353]; Kendall's W = 0.06; deletion fidelity: top group drop 0.2285 vs others 0.1147; AUROC full 0.653, all neutralised 0.449; Spearman ρ with BUS-BRA = 1.00
- busuclm: seed-mean φ = [+0.0449, +0.0665, +0.0489, +0.0508]; Kendall's W = 0.05; deletion fidelity: top group drop 0.2572 vs others 0.1588; AUROC full 0.681, all neutralised 0.470; Spearman ρ with BUS-BRA = -0.80

## roi — qubit groups

- busbra: seed-mean φ = [+0.1454, +0.0290, +0.0142, +0.0268, +0.0236, +0.0236, +0.0202, +0.0104]; Kendall's W = 0.19; deletion fidelity: top group drop 0.3469 vs others 0.1487; AUROC full 0.793, all neutralised 0.500
- breast: seed-mean φ = [+0.0688, +0.0243, +0.0115, +0.0271, +0.0244, +0.0268, +0.0211, +0.0084]; Kendall's W = 0.16; deletion fidelity: top group drop 0.2790 vs others 0.1267; AUROC full 0.714, all neutralised 0.502; Spearman ρ with BUS-BRA = 0.86
- busi: seed-mean φ = [+0.0455, +0.0082, +0.0072, +0.0282, +0.0243, +0.0166, +0.0165, +0.0081]; Kendall's W = 0.17; deletion fidelity: top group drop 0.2246 vs others 0.0953; AUROC full 0.653, all neutralised 0.498; Spearman ρ with BUS-BRA = 0.71
- busuclm: seed-mean φ = [+0.0233, +0.0285, +0.0143, +0.0216, +0.0198, +0.0252, +0.0145, +0.0046]; Kendall's W = 0.13; deletion fidelity: top group drop 0.2373 vs others 0.1234; AUROC full 0.681, all neutralised 0.530; Spearman ρ with BUS-BRA = 0.88

## whole — layer groups

- busbra: seed-mean φ = [+0.0473, +0.0565, +0.0590, +0.0536]; Kendall's W = 0.04; deletion fidelity: top group drop 0.3138 vs others 0.2214; AUROC full 0.725, all neutralised 0.509
- breast: seed-mean φ = [+0.0148, +0.0286, +0.0396, +0.0096]; Kendall's W = 0.13; deletion fidelity: top group drop 0.1953 vs others 0.0906; AUROC full 0.610, all neutralised 0.518; Spearman ρ with BUS-BRA = 0.80
- busi: seed-mean φ = [+0.0142, +0.0415, +0.0285, +0.0406]; Kendall's W = 0.01; deletion fidelity: top group drop 0.2328 vs others 0.1171; AUROC full 0.624, all neutralised 0.500; Spearman ρ with BUS-BRA = 0.40
- busuclm: seed-mean φ = [+0.0009, +0.0375, +0.0485, +0.0166]; Kendall's W = 0.24; deletion fidelity: top group drop 0.2044 vs others 0.0905; AUROC full 0.589, all neutralised 0.485; Spearman ρ with BUS-BRA = 1.00

## whole — qubit groups

- busbra: seed-mean φ = [+0.0565, +0.0567, +0.0289, +0.0479, +0.0302, +0.0074, +0.0094, +0.0001]; Kendall's W = 0.44; deletion fidelity: top group drop 0.2741 vs others 0.1112; AUROC full 0.725, all neutralised 0.488
- breast: seed-mean φ = [+0.0327, +0.0463, +0.0196, +0.0152, +0.0263, +0.0045, +0.0016, -0.0004]; Kendall's W = 0.27; deletion fidelity: top group drop 0.1780 vs others 0.0406; AUROC full 0.610, all neutralised 0.465; Spearman ρ with BUS-BRA = 0.90
- busi: seed-mean φ = [+0.0369, +0.0456, +0.0162, +0.0114, +0.0218, +0.0004, -0.0094, -0.0034]; Kendall's W = 0.28; deletion fidelity: top group drop 0.2183 vs others 0.0255; AUROC full 0.624, all neutralised 0.505; Spearman ρ with BUS-BRA = 0.86
- busuclm: seed-mean φ = [+0.0181, +0.0361, -0.0023, +0.0283, +0.0300, +0.0042, -0.0013, +0.0009]; Kendall's W = 0.14; deletion fidelity: top group drop 0.1425 vs others 0.0245; AUROC full 0.589, all neutralised 0.475; Spearman ρ with BUS-BRA = 0.69
