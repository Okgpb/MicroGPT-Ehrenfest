# Learning the Ehrenfest transition law with MicroGPT

## 1. Abstract

Phase 2 of *Learning Random Walks with MicroGPT — Harmonic Analysis and the Ehrenfest Model* studies how training length, initial state, and context change what the original-style model learns. This **FORMAL** result set contains 120 of 120 planned trained models, 120 conditional evaluations, and 7620 of 7620 model–test-start rollout evaluations. The completed models received 39,300,000 supervised targets in total. Completed rollouts cover 7,620,000,000 sampled transitions.

## 2. Research background

The experiment asks whether a small categorical language model learns the same next-state law across the entire urn, whether predictions vary with the available history, and whether local errors accumulate during free generation. The empirical comparator uses full training transition counts with undefined rows for zero outgoing observations.

## 3. Mathematical model

With N balls, the state x counts the balls in box A and ranges from 0 to N. The probability of moving to x+1 is (N−x)/N and the probability of moving to x−1 is x/N. The binomial law Bin(N, 1/2) is stationary. For a fixed start s, the support at time t has parity (s+t) mod 2, so the time-t law is calculated by iterating the transition matrix from a point mass at s. The expected state is N/2 + (s−N/2)(1−2/N)^t. The latter-half time occupation is compared with both the finite-time average of the exact laws and the stationary binomial. Independent exact-simulator samples provide a finite-sample comparison.

## 4. MicroGPT architecture

The model reuses the Phase 1 block with one layer, four attention heads, width 16, MLP width 64, ReLU, RMSNorm, untied readout, and learned token and absolute positional embeddings. Each state is a categorical token. The initialization standard deviation is 0.08. Adam uses learning rate 0.01 with linear decay, β₁=0.85, β₂=0.99, and ε=10⁻⁸.

## 5. Experimental design

The formal design has 40 configurations and 120 independent runs. N=50 uses L=10, 100, 1000 and starts 50, 40, 30, uniform, and 20. N=100 uses L=200 and starts 100, 80, 60, uniform, and 40. Each configuration uses seeds 11, 17, and 29. L counts transitions and each trajectory contains L+1 states. This result set uses 1000 training, 128 validation, and 256 test trajectories per model. The common probe has 32 paths per state of length 100. Rollout uses 1000 paths per evaluated start and reports T=100, 1000. The formal mode supplies 1,000 updates and 1,000 paths per start.

## 6. Context strategies

Variable context uses C=L. Fixed context uses C=16, with consecutive training windows sharing their boundary token to retain every target exactly once. Window cross-entropies are summed and divided by L before one Adam update for each trajectory. Both strategies share split data, shuffled order, and all initial weight entries they have in common. Absolute positions restart in each window. During evaluation and generation the rolling suffix is continuously renumbered. At L=10 the fixed model leaves positions 10–15 without training gradients, while evaluation can reach those positions.

## 7. Training data coverage

Coverage counts supervision by input state, including rarely seen inputs with counts 1–99 and frequently observed inputs with counts ≥100. A final-position token contributes target and token counts. The table reports equal-state single-token TV within each group, averaged over the available seeds. An em dash indicates an undefined group.

| N | L | Train start | Context | Seeds | Unseen TV | Rare TV | Observed TV | Boundary TV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | 50 | variable_context | 3 | 1.000 ± 0.000 | — | 0.457 ± 0.134 | 0.500 ± 0.000 |
| 50 | 10 | 50 | fixed_context | 3 | 1.000 ± 0.000 | — | 0.457 ± 0.134 | 0.500 ± 0.000 |
| 50 | 10 | 40 | variable_context | 3 | 1.000 ± 0.000 | 0.646 ± 0.026 | 0.175 ± 0.043 | 1.000 ± 0.000 |
| 50 | 10 | 40 | fixed_context | 3 | 1.000 ± 0.000 | 0.646 ± 0.026 | 0.175 ± 0.043 | 1.000 ± 0.000 |
| 50 | 10 | 30 | variable_context | 3 | 1.000 ± 0.000 | 0.749 ± 0.056 | 0.235 ± 0.090 | 1.000 ± 0.000 |
| 50 | 10 | 30 | fixed_context | 3 | 1.000 ± 0.000 | 0.749 ± 0.056 | 0.235 ± 0.090 | 1.000 ± 0.000 |
| 50 | 10 | uniform | variable_context | 3 | — | 0.052 ± 0.010 | 0.088 ± 0.019 | 0.080 ± 0.031 |
| 50 | 10 | uniform | fixed_context | 3 | — | 0.052 ± 0.010 | 0.088 ± 0.019 | 0.080 ± 0.031 |
| 50 | 10 | 20 | variable_context | 3 | 1.000 ± 0.000 | 0.808 ± 0.049 | 0.258 ± 0.044 | 1.000 ± 0.000 |
| 50 | 10 | 20 | fixed_context | 3 | 1.000 ± 0.000 | 0.808 ± 0.049 | 0.258 ± 0.044 | 1.000 ± 0.000 |
| 50 | 100 | 50 | variable_context | 3 | 1.000 ± 0.000 | 0.998 ± 0.001 | 0.393 ± 0.069 | 0.501 ± 0.000 |
| 50 | 100 | 50 | fixed_context | 3 | 0.998 ± 0.001 | 0.764 ± 0.062 | 0.063 ± 0.016 | 0.501 ± 0.001 |
| 50 | 100 | 40 | variable_context | 3 | 1.000 ± 0.000 | 0.881 ± 0.027 | 0.209 ± 0.055 | 1.000 ± 0.000 |
| 50 | 100 | 40 | fixed_context | 3 | 0.997 ± 0.001 | 0.725 ± 0.054 | 0.078 ± 0.016 | 0.999 ± 0.001 |
| 50 | 100 | 30 | variable_context | 3 | 1.000 ± 0.000 | 0.918 ± 0.046 | 0.164 ± 0.020 | 1.000 ± 0.000 |
| 50 | 100 | 30 | fixed_context | 3 | 0.998 ± 0.001 | 0.700 ± 0.050 | 0.085 ± 0.028 | 0.999 ± 0.001 |
| 50 | 100 | uniform | variable_context | 3 | — | 0.079 ± 0.027 | 0.059 ± 0.007 | 0.155 ± 0.090 |
| 50 | 100 | uniform | fixed_context | 3 | — | 0.081 ± 0.023 | 0.053 ± 0.004 | 0.168 ± 0.085 |
| 50 | 100 | 20 | variable_context | 3 | 1.000 ± 0.000 | 0.947 ± 0.021 | 0.248 ± 0.070 | 1.000 ± 0.000 |
| 50 | 100 | 20 | fixed_context | 3 | 0.998 ± 0.002 | 0.781 ± 0.034 | 0.100 ± 0.035 | 1.000 ± 0.000 |
| 50 | 1000 | 50 | variable_context | 3 | 1.000 ± 0.000 | 0.990 ± 0.011 | 0.385 ± 0.078 | 0.502 ± 0.000 |
| 50 | 1000 | 50 | fixed_context | 3 | 1.000 ± 0.000 | 0.818 ± 0.129 | 0.157 ± 0.044 | 0.503 ± 0.000 |
| 50 | 1000 | 40 | variable_context | 3 | 0.999 ± 0.001 | 0.849 ± 0.007 | 0.230 ± 0.050 | 1.000 ± 0.001 |
| 50 | 1000 | 40 | fixed_context | 3 | 1.000 ± 0.000 | 0.744 ± 0.081 | 0.161 ± 0.056 | 1.000 ± 0.000 |
| 50 | 1000 | 30 | variable_context | 3 | 1.000 ± 0.000 | 0.925 ± 0.083 | 0.233 ± 0.029 | 1.000 ± 0.000 |
| 50 | 1000 | 30 | fixed_context | 3 | 1.000 ± 0.000 | 0.821 ± 0.087 | 0.173 ± 0.038 | 1.000 ± 0.000 |
| 50 | 1000 | uniform | variable_context | 3 | — | 0.198 ± 0.075 | 0.066 ± 0.011 | 0.415 ± 0.265 |
| 50 | 1000 | uniform | fixed_context | 3 | — | 0.203 ± 0.066 | 0.046 ± 0.003 | 0.416 ± 0.217 |
| 50 | 1000 | 20 | variable_context | 3 | 1.000 ± 0.000 | 0.879 ± 0.117 | 0.178 ± 0.016 | 1.000 ± 0.000 |
| 50 | 1000 | 20 | fixed_context | 3 | 1.000 ± 0.000 | 0.831 ± 0.102 | 0.178 ± 0.043 | 1.000 ± 0.000 |
| 100 | 200 | 100 | variable_context | 3 | 1.000 ± 0.000 | 0.998 ± 0.002 | 0.397 ± 0.018 | 0.501 ± 0.001 |
| 100 | 200 | 100 | fixed_context | 3 | 1.000 ± 0.000 | 0.820 ± 0.119 | 0.093 ± 0.015 | 0.501 ± 0.000 |
| 100 | 200 | 80 | variable_context | 3 | 1.000 ± 0.000 | 0.894 ± 0.023 | 0.326 ± 0.046 | 1.000 ± 0.000 |
| 100 | 200 | 80 | fixed_context | 3 | 0.999 ± 0.000 | 0.759 ± 0.062 | 0.129 ± 0.020 | 1.000 ± 0.000 |
| 100 | 200 | 60 | variable_context | 3 | 1.000 ± 0.000 | 0.932 ± 0.012 | 0.209 ± 0.043 | 1.000 ± 0.000 |
| 100 | 200 | 60 | fixed_context | 3 | 0.999 ± 0.001 | 0.784 ± 0.074 | 0.115 ± 0.014 | 1.000 ± 0.000 |
| 100 | 200 | uniform | variable_context | 3 | — | 0.117 ± 0.042 | 0.060 ± 0.005 | 0.373 ± 0.234 |
| 100 | 200 | uniform | fixed_context | 3 | — | 0.135 ± 0.043 | 0.052 ± 0.003 | 0.470 ± 0.156 |
| 100 | 200 | 40 | variable_context | 3 | 1.000 ± 0.000 | 0.919 ± 0.053 | 0.230 ± 0.018 | 1.000 ± 0.000 |
| 100 | 200 | 40 | fixed_context | 3 | 0.998 ± 0.001 | 0.753 ± 0.057 | 0.107 ± 0.013 | 1.000 ± 0.000 |

## 8. Conditional probability results

Each probe uses all N+1 vocabulary outcomes. A single token measures how a sequence begins. Common real histories measure predictions when the model has a valid past with rolling context. The reported history TV is the mean TV of individual predictions. The per-state files also give TV of the history-averaged distribution and the dispersion across histories. The mean within-state full-distribution L2 dispersion over the saved common-probe model–state rows is **0.204**.

| N | L | Train start | Context | Seeds | Balanced TV | Weighted TV | Illegal mass¹ | Input coverage | Δ empirical TV² | Test NLL | Exact test NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | 50 | variable_context | 3 | 0.837 ± 0.007 | 0.986 ± 0.001 | 0.825 ± 0.007 | 0.196 ± 0.000 | 0.175 ± 0.044 | 0.273 ± 0.012 | 0.266 ± 0.010 |
| 50 | 10 | 50 | fixed_context | 3 | 0.837 ± 0.007 | 0.984 ± 0.003 | 0.825 ± 0.006 | 0.196 ± 0.000 | 0.175 ± 0.045 | 0.273 ± 0.012 | 0.266 ± 0.010 |
| 50 | 10 | 40 | variable_context | 3 | 0.780 ± 0.009 | 0.874 ± 0.011 | 0.773 ± 0.010 | 0.268 ± 0.011 | 0.156 ± 0.052 | 0.571 ± 0.010 | 0.554 ± 0.007 |
| 50 | 10 | 40 | fixed_context | 3 | 0.783 ± 0.007 | 0.883 ± 0.012 | 0.773 ± 0.006 | 0.268 ± 0.011 | 0.165 ± 0.052 | 0.571 ± 0.010 | 0.554 ± 0.007 |
| 50 | 10 | 30 | variable_context | 3 | 0.766 ± 0.003 | 0.419 ± 0.026 | 0.751 ± 0.001 | 0.320 ± 0.011 | 0.209 ± 0.027 | 0.699 ± 0.005 | 0.676 ± 0.002 |
| 50 | 10 | 30 | fixed_context | 3 | 0.763 ± 0.012 | 0.408 ± 0.021 | 0.743 ± 0.014 | 0.320 ± 0.011 | 0.200 ± 0.029 | 0.699 ± 0.005 | 0.676 ± 0.002 |
| 50 | 10 | uniform | variable_context | 3 | 0.082 ± 0.008 | 0.102 ± 0.012 | 0.029 ± 0.002 | 1.000 ± 0.000 | 0.062 ± 0.007 | 0.612 ± 0.006 | 0.562 ± 0.005 |
| 50 | 10 | uniform | fixed_context | 3 | 0.095 ± 0.009 | 0.120 ± 0.020 | 0.034 ± 0.003 | 1.000 ± 0.000 | 0.074 ± 0.008 | 0.612 ± 0.006 | 0.562 ± 0.005 |
| 50 | 10 | 20 | variable_context | 3 | 0.766 ± 0.003 | 0.404 ± 0.008 | 0.754 ± 0.008 | 0.333 ± 0.020 | 0.232 ± 0.047 | 0.707 ± 0.013 | 0.679 ± 0.003 |
| 50 | 10 | 20 | fixed_context | 3 | 0.766 ± 0.008 | 0.401 ± 0.027 | 0.753 ± 0.008 | 0.333 ± 0.020 | 0.230 ± 0.068 | 0.707 ± 0.013 | 0.679 ± 0.003 |
| 50 | 100 | 50 | variable_context | 3 | 0.387 ± 0.005 | 0.124 ± 0.009 | 0.345 ± 0.007 | 0.778 ± 0.023 | 0.186 ± 0.027 | 0.623 ± 0.001 | 0.612 ± 0.001 |
| 50 | 100 | 50 | fixed_context | 3 | 0.348 ± 0.013 | 0.113 ± 0.018 | 0.326 ± 0.010 | 0.778 ± 0.023 | 0.136 ± 0.038 | 0.642 ± 0.012 | 0.612 ± 0.001 |
| 50 | 100 | 40 | variable_context | 3 | 0.489 ± 0.009 | 0.113 ± 0.008 | 0.466 ± 0.008 | 0.654 ± 0.011 | 0.189 ± 0.021 | 0.673 ± 0.002 | 0.660 ± 0.000 |
| 50 | 100 | 40 | fixed_context | 3 | 0.491 ± 0.012 | 0.116 ± 0.015 | 0.473 ± 0.006 | 0.654 ± 0.011 | 0.191 ± 0.026 | 0.687 ± 0.002 | 0.660 ± 0.000 |
| 50 | 100 | 30 | variable_context | 3 | 0.569 ± 0.004 | 0.122 ± 0.006 | 0.548 ± 0.005 | 0.582 ± 0.030 | 0.218 ± 0.041 | 0.693 ± 0.003 | 0.681 ± 0.000 |
| 50 | 100 | 30 | fixed_context | 3 | 0.586 ± 0.016 | 0.143 ± 0.021 | 0.567 ± 0.016 | 0.582 ± 0.030 | 0.247 ± 0.050 | 0.714 ± 0.017 | 0.681 ± 0.000 |
| 50 | 100 | uniform | variable_context | 3 | 0.065 ± 0.006 | 0.049 ± 0.004 | 0.024 ± 0.005 | 1.000 ± 0.000 | 0.053 ± 0.005 | 0.677 ± 0.002 | 0.662 ± 0.002 |
| 50 | 100 | uniform | fixed_context | 3 | 0.057 ± 0.003 | 0.035 ± 0.003 | 0.024 ± 0.005 | 1.000 ± 0.000 | 0.045 ± 0.003 | 0.673 ± 0.001 | 0.662 ± 0.002 |
| 50 | 100 | 20 | variable_context | 3 | 0.577 ± 0.015 | 0.130 ± 0.013 | 0.554 ± 0.013 | 0.582 ± 0.030 | 0.232 ± 0.033 | 0.692 ± 0.003 | 0.682 ± 0.000 |
| 50 | 100 | 20 | fixed_context | 3 | 0.598 ± 0.023 | 0.144 ± 0.019 | 0.583 ± 0.022 | 0.582 ± 0.030 | 0.268 ± 0.033 | 0.713 ± 0.013 | 0.682 ± 0.000 |
| 50 | 1000 | 50 | variable_context | 3 | 0.338 ± 0.008 | 0.091 ± 0.003 | 0.287 ± 0.009 | 0.817 ± 0.011 | 0.176 ± 0.003 | 0.681 ± 0.001 | 0.676 ± 0.000 |
| 50 | 1000 | 50 | fixed_context | 3 | 0.325 ± 0.019 | 0.100 ± 0.025 | 0.292 ± 0.015 | 0.817 ± 0.011 | 0.160 ± 0.014 | 0.717 ± 0.025 | 0.676 ± 0.000 |
| 50 | 1000 | 40 | variable_context | 3 | 0.438 ± 0.003 | 0.082 ± 0.001 | 0.407 ± 0.004 | 0.693 ± 0.023 | 0.170 ± 0.021 | 0.686 ± 0.000 | 0.681 ± 0.000 |
| 50 | 1000 | 40 | fixed_context | 3 | 0.470 ± 0.024 | 0.104 ± 0.022 | 0.442 ± 0.020 | 0.693 ± 0.023 | 0.215 ± 0.012 | 0.715 ± 0.025 | 0.681 ± 0.000 |
| 50 | 1000 | 30 | variable_context | 3 | 0.504 ± 0.010 | 0.100 ± 0.009 | 0.475 ± 0.009 | 0.647 ± 0.034 | 0.204 ± 0.038 | 0.688 ± 0.000 | 0.683 ± 0.000 |
| 50 | 1000 | 30 | fixed_context | 3 | 0.532 ± 0.020 | 0.121 ± 0.021 | 0.508 ± 0.018 | 0.647 ± 0.034 | 0.248 ± 0.007 | 0.718 ± 0.022 | 0.683 ± 0.000 |
| 50 | 1000 | uniform | variable_context | 3 | 0.079 ± 0.015 | 0.035 ± 0.001 | 0.048 ± 0.015 | 1.000 ± 0.000 | 0.069 ± 0.015 | 0.686 ± 0.000 | 0.681 ± 0.000 |
| 50 | 1000 | uniform | fixed_context | 3 | 0.069 ± 0.015 | 0.020 ± 0.001 | 0.049 ± 0.013 | 1.000 ± 0.000 | 0.058 ± 0.015 | 0.684 ± 0.000 | 0.681 ± 0.000 |
| 50 | 1000 | 20 | variable_context | 3 | 0.501 ± 0.008 | 0.095 ± 0.004 | 0.474 ± 0.007 | 0.654 ± 0.041 | 0.207 ± 0.042 | 0.688 ± 0.000 | 0.683 ± 0.000 |
| 50 | 1000 | 20 | fixed_context | 3 | 0.535 ± 0.016 | 0.121 ± 0.017 | 0.511 ± 0.014 | 0.654 ± 0.041 | 0.260 ± 0.018 | 0.716 ± 0.019 | 0.683 ± 0.000 |
| 100 | 200 | 100 | variable_context | 3 | 0.442 ± 0.005 | 0.247 ± 0.008 | 0.400 ± 0.008 | 0.673 ± 0.020 | 0.147 ± 0.012 | 0.630 ± 0.001 | 0.617 ± 0.001 |
| 100 | 200 | 100 | fixed_context | 3 | 0.421 ± 0.018 | 0.248 ± 0.031 | 0.394 ± 0.017 | 0.673 ± 0.020 | 0.117 ± 0.014 | 0.673 ± 0.037 | 0.617 ± 0.001 |
| 100 | 200 | 80 | variable_context | 3 | 0.573 ± 0.006 | 0.239 ± 0.008 | 0.549 ± 0.007 | 0.521 ± 0.015 | 0.151 ± 0.008 | 0.678 ± 0.002 | 0.665 ± 0.001 |
| 100 | 200 | 80 | fixed_context | 3 | 0.584 ± 0.014 | 0.255 ± 0.023 | 0.563 ± 0.016 | 0.521 ± 0.015 | 0.171 ± 0.010 | 0.707 ± 0.019 | 0.665 ± 0.001 |
| 100 | 200 | 60 | variable_context | 3 | 0.685 ± 0.005 | 0.287 ± 0.007 | 0.668 ± 0.005 | 0.419 ± 0.021 | 0.210 ± 0.041 | 0.697 ± 0.001 | 0.686 ± 0.000 |
| 100 | 200 | 60 | fixed_context | 3 | 0.697 ± 0.010 | 0.305 ± 0.014 | 0.684 ± 0.012 | 0.419 ± 0.021 | 0.238 ± 0.022 | 0.715 ± 0.014 | 0.686 ± 0.000 |
| 100 | 200 | uniform | variable_context | 3 | 0.071 ± 0.006 | 0.054 ± 0.001 | 0.033 ± 0.008 | 1.000 ± 0.000 | 0.058 ± 0.006 | 0.684 ± 0.002 | 0.667 ± 0.002 |
| 100 | 200 | uniform | fixed_context | 3 | 0.066 ± 0.005 | 0.041 ± 0.001 | 0.035 ± 0.008 | 1.000 ± 0.000 | 0.052 ± 0.005 | 0.679 ± 0.001 | 0.667 ± 0.002 |
| 100 | 200 | 40 | variable_context | 3 | 0.683 ± 0.004 | 0.285 ± 0.005 | 0.666 ± 0.003 | 0.429 ± 0.021 | 0.228 ± 0.024 | 0.698 ± 0.001 | 0.686 ± 0.000 |
| 100 | 200 | 40 | fixed_context | 3 | 0.696 ± 0.010 | 0.308 ± 0.017 | 0.683 ± 0.013 | 0.429 ± 0.021 | 0.260 ± 0.007 | 0.722 ± 0.016 | 0.686 ± 0.000 |

¹ Equally weighted across states in the common-history probe. ² MicroGPT mean TV minus empirical mean TV on the same training-observed states. Positive values favor the empirical estimate. The NLL columns use independent model test trajectories and the corresponding exact-law NLL. Means and sample standard deviations describe available training seeds.

## 9. Sequence length

Matched changes below subtract the L=10 results from L=1000 for the same seed, start, and strategy at N=50. Negative TV changes indicate improvement in the common-history probe. The intermediate L=100 results appear in the full table and sequence-length figures. Each length increases the available observations and changes the position distribution. L=10, 100, 200, and 1000 supply 10,000, 100,000, 200,000, and 1,000,000 supervised tokens per formal model respectively.

| Train start | Context | Matched seeds | Δ balanced TV | Δ input coverage |
| --- | --- | --- | --- | --- |
| 50 | variable_context | 3 | -0.499 ± 0.007 | 0.621 ± 0.011 |
| 50 | fixed_context | 3 | -0.512 ± 0.017 | 0.621 ± 0.011 |
| 40 | variable_context | 3 | -0.342 ± 0.011 | 0.425 ± 0.011 |
| 40 | fixed_context | 3 | -0.313 ± 0.027 | 0.425 ± 0.011 |
| 30 | variable_context | 3 | -0.261 ± 0.010 | 0.327 ± 0.030 |
| 30 | fixed_context | 3 | -0.230 ± 0.011 | 0.327 ± 0.030 |
| uniform | variable_context | 3 | -0.004 ± 0.010 | 0.000 ± 0.000 |
| uniform | fixed_context | 3 | -0.026 ± 0.006 | 0.000 ± 0.000 |
| 20 | variable_context | 3 | -0.265 ± 0.008 | 0.320 ± 0.030 |
| 20 | fixed_context | 3 | -0.231 ± 0.019 | 0.320 ± 0.030 |

The training token share within states 20–30 measures concentration around N/2=25. It includes the initial token and uses one copy of shared data per seed.

| Train start | Matched seeds | L=10 share | L=1000 share |
| --- | --- | --- | --- |
| 50 | 3 | 0.000 ± 0.000 | 0.848 ± 0.003 |
| 40 | 3 | 0.003 ± 0.000 | 0.859 ± 0.003 |
| 30 | 3 | 0.778 ± 0.004 | 0.880 ± 0.003 |
| uniform | 3 | 0.263 ± 0.008 | 0.864 ± 0.003 |
| 20 | 3 | 0.787 ± 0.008 | 0.880 ± 0.002 |

## 10. Training initial state

Matching N, L, and context gives a comparison of the five starting conditions. A uniform start draws once per trajectory. Occupancy curves distinguish broad starting support from the distribution of outgoing supervision. The coverage and conditional tables show whether wider support improves probabilities at distant states.

| N | L | Context | Matched seeds | Uniform − available fixed-start mean TV |
| --- | --- | --- | --- | --- |
| 50 | 10 | variable_context | 3 | -0.705 ± 0.008 |
| 50 | 10 | fixed_context | 3 | -0.693 ± 0.010 |
| 50 | 100 | variable_context | 3 | -0.440 ± 0.010 |
| 50 | 100 | fixed_context | 3 | -0.449 ± 0.015 |
| 50 | 1000 | variable_context | 3 | -0.366 ± 0.021 |
| 50 | 1000 | fixed_context | 3 | -0.397 ± 0.028 |
| 100 | 200 | variable_context | 3 | -0.524 ± 0.009 |
| 100 | 200 | fixed_context | 3 | -0.534 ± 0.016 |

## 11. Context length

Variable context achieved lower state-balanced common-history TV in **35 of 60** available matched start/seed pairs. The table summarizes differences across paired conditions within each N and L. The parameter and runtime plots show the absolute-position parameter budget and computation for each strategy.

| N | L | Matched start/seed pairs | Variable − fixed balanced TV |
| --- | --- | --- | --- |
| 50 | 10 | 15 | -0.002 ± 0.009 |
| 50 | 100 | 15 | 0.002 ± 0.023 |
| 50 | 1000 | 15 | -0.014 ± 0.025 |
| 100 | 200 | 15 | -0.002 ± 0.016 |

For the **15** completed L=10 pairs, the maximum absolute difference between paired first-step probabilities is **0**. Both models see the same training positions through index 9. The C=16 model can use six additional positions once an evaluation history exceeds ten tokens.

## 12. Cross-initial-condition generalization

The heatmaps cover all legal testing states. Gray cells indicate a missing combination. Reported rollout aggregates use the starts completed in this snapshot. Array archives contain every generated state including the initial state, two horizons from a single trajectory, the full time distribution, and the first-illegal-event data.

The table first averages over available test starts for each seed at T=1000, then reports the mean and sample SD across seeds.

| N | L | Train start | Context | Seeds | Illegal rate | Any illegal | Terminal TV | Wrong parity | Mean RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | 50 | variable_context | 3 | 0.259 ± 0.043 | 1.000 ± 0.000 | 0.998 ± 0.003 | 0.500 ± 0.001 | 17.373 ± 0.094 |
| 50 | 10 | 50 | fixed_context | 3 | 0.178 ± 0.058 | 1.000 ± 0.000 | 0.992 ± 0.012 | 0.499 ± 0.002 | 17.497 ± 1.211 |
| 50 | 10 | 40 | variable_context | 3 | 0.136 ± 0.016 | 1.000 ± 0.000 | 0.919 ± 0.024 | 0.501 ± 0.001 | 9.577 ± 0.923 |
| 50 | 10 | 40 | fixed_context | 3 | 0.076 ± 0.004 | 1.000 ± 0.000 | 0.930 ± 0.013 | 0.502 ± 0.002 | 10.667 ± 0.390 |
| 50 | 10 | 30 | variable_context | 3 | 0.060 ± 0.009 | 1.000 ± 0.000 | 0.546 ± 0.031 | 0.497 ± 0.003 | 3.318 ± 0.393 |
| 50 | 10 | 30 | fixed_context | 3 | 0.057 ± 0.026 | 1.000 ± 0.000 | 0.591 ± 0.040 | 0.497 ± 0.001 | 3.586 ± 0.398 |
| 50 | 10 | uniform | variable_context | 3 | 0.030 ± 0.000 | 1.000 ± 0.000 | 0.559 ± 0.009 | 0.500 ± 0.005 | 1.127 ± 0.745 |
| 50 | 10 | uniform | fixed_context | 3 | 0.039 ± 0.003 | 1.000 ± 0.000 | 0.609 ± 0.039 | 0.500 ± 0.001 | 2.041 ± 0.762 |
| 50 | 10 | 20 | variable_context | 3 | 0.072 ± 0.032 | 1.000 ± 0.000 | 0.549 ± 0.026 | 0.500 ± 0.003 | 3.260 ± 0.465 |
| 50 | 10 | 20 | fixed_context | 3 | 0.046 ± 0.020 | 1.000 ± 0.000 | 0.554 ± 0.040 | 0.500 ± 0.001 | 3.437 ± 0.581 |
| 50 | 100 | 50 | variable_context | 3 | 0.012 ± 0.000 | 1.000 ± 0.000 | 0.514 ± 0.005 | 0.502 ± 0.003 | 2.414 ± 0.279 |
| 50 | 100 | 50 | fixed_context | 3 | 0.019 ± 0.003 | 1.000 ± 0.000 | 0.532 ± 0.010 | 0.499 ± 0.001 | 2.254 ± 0.110 |
| 50 | 100 | 40 | variable_context | 3 | 0.011 ± 0.001 | 1.000 ± 0.000 | 0.510 ± 0.010 | 0.500 ± 0.002 | 1.627 ± 0.264 |
| 50 | 100 | 40 | fixed_context | 3 | 0.018 ± 0.005 | 1.000 ± 0.000 | 0.513 ± 0.014 | 0.500 ± 0.001 | 1.797 ± 0.377 |
| 50 | 100 | 30 | variable_context | 3 | 0.009 ± 0.001 | 0.999 ± 0.000 | 0.504 ± 0.006 | 0.500 ± 0.003 | 1.342 ± 0.097 |
| 50 | 100 | 30 | fixed_context | 3 | 0.019 ± 0.003 | 1.000 ± 0.000 | 0.505 ± 0.006 | 0.501 ± 0.001 | 1.351 ± 0.060 |
| 50 | 100 | uniform | variable_context | 3 | 0.005 ± 0.000 | 0.993 ± 0.001 | 0.419 ± 0.018 | 0.416 ± 0.019 | 0.344 ± 0.106 |
| 50 | 100 | uniform | fixed_context | 3 | 0.005 ± 0.000 | 0.989 ± 0.001 | 0.417 ± 0.018 | 0.414 ± 0.016 | 0.321 ± 0.074 |
| 50 | 100 | 20 | variable_context | 3 | 0.013 ± 0.002 | 1.000 ± 0.000 | 0.511 ± 0.015 | 0.501 ± 0.001 | 1.485 ± 0.371 |
| 50 | 100 | 20 | fixed_context | 3 | 0.025 ± 0.000 | 1.000 ± 0.000 | 0.503 ± 0.002 | 0.501 ± 0.001 | 1.507 ± 0.293 |
| 50 | 1000 | 50 | variable_context | 3 | 0.003 ± 0.000 | 0.962 ± 0.003 | 0.484 ± 0.019 | 0.475 ± 0.013 | 1.859 ± 0.049 |
| 50 | 1000 | 50 | fixed_context | 3 | 0.026 ± 0.017 | 0.999 ± 0.002 | 0.516 ± 0.015 | 0.500 ± 0.003 | 1.170 ± 0.106 |
| 50 | 1000 | 40 | variable_context | 3 | 0.003 ± 0.000 | 0.950 ± 0.003 | 0.476 ± 0.017 | 0.468 ± 0.013 | 1.241 ± 0.117 |
| 50 | 1000 | 40 | fixed_context | 3 | 0.022 ± 0.016 | 0.999 ± 0.002 | 0.505 ± 0.006 | 0.500 ± 0.003 | 1.179 ± 0.016 |
| 50 | 1000 | 30 | variable_context | 3 | 0.003 ± 0.000 | 0.959 ± 0.005 | 0.486 ± 0.015 | 0.478 ± 0.011 | 1.212 ± 0.008 |
| 50 | 1000 | 30 | fixed_context | 3 | 0.022 ± 0.015 | 0.999 ± 0.002 | 0.506 ± 0.008 | 0.500 ± 0.002 | 1.361 ± 0.109 |
| 50 | 1000 | uniform | variable_context | 3 | 0.002 ± 0.000 | 0.869 ± 0.015 | 0.277 ± 0.014 | 0.275 ± 0.013 | 0.437 ± 0.076 |
| 50 | 1000 | uniform | fixed_context | 3 | 0.002 ± 0.000 | 0.809 ± 0.027 | 0.273 ± 0.022 | 0.270 ± 0.022 | 0.442 ± 0.123 |
| 50 | 1000 | 20 | variable_context | 3 | 0.003 ± 0.000 | 0.957 ± 0.002 | 0.485 ± 0.016 | 0.476 ± 0.010 | 1.201 ± 0.033 |
| 50 | 1000 | 20 | fixed_context | 3 | 0.021 ± 0.015 | 0.999 ± 0.002 | 0.506 ± 0.011 | 0.500 ± 0.000 | 1.326 ± 0.151 |
| 100 | 200 | 100 | variable_context | 3 | 0.016 ± 0.005 | 1.000 ± 0.000 | 0.551 ± 0.028 | 0.502 ± 0.001 | 7.635 ± 0.859 |
| 100 | 200 | 100 | fixed_context | 3 | 0.042 ± 0.028 | 1.000 ± 0.000 | 0.650 ± 0.047 | 0.500 ± 0.002 | 9.240 ± 2.140 |
| 100 | 200 | 80 | variable_context | 3 | 0.011 ± 0.002 | 1.000 ± 0.000 | 0.527 ± 0.011 | 0.498 ± 0.001 | 5.149 ± 0.657 |
| 100 | 200 | 80 | fixed_context | 3 | 0.029 ± 0.009 | 1.000 ± 0.000 | 0.558 ± 0.031 | 0.501 ± 0.003 | 5.238 ± 0.862 |
| 100 | 200 | 60 | variable_context | 3 | 0.011 ± 0.002 | 1.000 ± 0.000 | 0.518 ± 0.013 | 0.498 ± 0.004 | 4.128 ± 0.160 |
| 100 | 200 | 60 | fixed_context | 3 | 0.024 ± 0.013 | 1.000 ± 0.000 | 0.504 ± 0.004 | 0.500 ± 0.001 | 4.102 ± 0.454 |
| 100 | 200 | uniform | variable_context | 3 | 0.006 ± 0.000 | 0.995 ± 0.001 | 0.455 ± 0.020 | 0.446 ± 0.021 | 1.380 ± 0.511 |
| 100 | 200 | uniform | fixed_context | 3 | 0.005 ± 0.000 | 0.991 ± 0.000 | 0.457 ± 0.007 | 0.449 ± 0.006 | 1.124 ± 0.126 |
| 100 | 200 | 40 | variable_context | 3 | 0.010 ± 0.004 | 1.000 ± 0.000 | 0.529 ± 0.019 | 0.500 ± 0.002 | 4.366 ± 0.592 |
| 100 | 200 | 40 | fixed_context | 3 | 0.019 ± 0.006 | 1.000 ± 0.000 | 0.525 ± 0.018 | 0.501 ± 0.002 | 4.753 ± 0.633 |

## 13. Training from 50 and testing from 0

The true first move from 0 is up to 1 with probability one. Thus first-step TV equals one minus the model's probability of predicting state 1. The plots use path indices 0, 1, and 2 for every seed and compare the mean, exact time law, survival, jump sizes, and conditional error.

| L | Context | T | Seeds | First-step TV | Illegal rate | Any illegal | Wrong parity | Terminal TV | Simulator terminal TV | Mean RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | variable_context | 100 | 3 | 1.000 ± 0.000 | 0.246 ± 0.039 | 1.000 ± 0.000 | 0.365 ± 0.015 | 1.000 ± 0.001 | 0.033 ± 0.000 | 24.350 ± 0.089 |
| 10 | variable_context | 1000 | 3 | 1.000 ± 0.000 | 0.259 ± 0.043 | 1.000 ± 0.000 | 0.382 ± 0.008 | 0.998 ± 0.001 | 0.052 ± 0.000 | 18.127 ± 0.096 |
| 10 | fixed_context | 100 | 3 | 1.000 ± 0.000 | 0.172 ± 0.050 | 1.000 ± 0.000 | 0.448 ± 0.021 | 0.991 ± 0.016 | 0.033 ± 0.000 | 24.506 ± 0.979 |
| 10 | fixed_context | 1000 | 3 | 1.000 ± 0.000 | 0.179 ± 0.058 | 1.000 ± 0.000 | 0.455 ± 0.031 | 0.992 ± 0.013 | 0.052 ± 0.000 | 18.254 ± 1.189 |
| 100 | variable_context | 100 | 3 | 1.000 ± 0.000 | 0.016 ± 0.000 | 1.000 ± 0.000 | 0.051 ± 0.004 | 0.122 ± 0.025 | 0.033 ± 0.000 | 16.932 ± 0.052 |
| 100 | variable_context | 1000 | 3 | 1.000 ± 0.000 | 0.012 ± 0.000 | 1.000 ± 0.000 | 0.488 ± 0.025 | 0.499 ± 0.016 | 0.052 ± 0.000 | 5.450 ± 0.062 |
| 100 | fixed_context | 100 | 3 | 0.999 ± 0.001 | 0.027 ± 0.003 | 1.000 ± 0.000 | 0.438 ± 0.046 | 0.486 ± 0.041 | 0.033 ± 0.000 | 10.048 ± 0.728 |
| 100 | fixed_context | 1000 | 3 | 0.999 ± 0.001 | 0.019 ± 0.003 | 1.000 ± 0.000 | 0.505 ± 0.006 | 0.532 ± 0.013 | 0.052 ± 0.000 | 3.669 ± 0.170 |
| 1000 | variable_context | 100 | 3 | 1.000 ± 0.000 | 0.015 ± 0.000 | 1.000 ± 0.000 | 0.059 ± 0.011 | 0.110 ± 0.012 | 0.033 ± 0.000 | 16.689 ± 0.017 |
| 1000 | variable_context | 1000 | 3 | 1.000 ± 0.000 | 0.003 ± 0.000 | 1.000 ± 0.000 | 0.098 ± 0.028 | 0.119 ± 0.028 | 0.052 ± 0.000 | 5.304 ± 0.005 |
| 1000 | fixed_context | 100 | 3 | 1.000 ± 0.000 | 0.033 ± 0.015 | 1.000 ± 0.000 | 0.412 ± 0.115 | 0.427 ± 0.125 | 0.033 ± 0.000 | 8.571 ± 0.578 |
| 1000 | fixed_context | 1000 | 3 | 1.000 ± 0.000 | 0.026 ± 0.017 | 1.000 ± 0.000 | 0.482 ± 0.012 | 0.499 ± 0.009 | 0.052 ± 0.000 | 2.777 ± 0.193 |

## 14. Training from 100 and testing from 0

The same boundary experiment at N=100 tests transfer across a wider state space.

| L | Context | T | Seeds | First-step TV | Illegal rate | Any illegal | Wrong parity | Terminal TV | Simulator terminal TV | Mean RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | variable_context | 100 | 3 | 1.000 ± 0.000 | 0.018 ± 0.000 | 1.000 ± 0.000 | 0.079 ± 0.013 | 0.829 ± 0.005 | 0.053 ± 0.000 | 47.984 ± 0.234 |
| 200 | variable_context | 1000 | 3 | 1.000 ± 0.000 | 0.016 ± 0.005 | 1.000 ± 0.000 | 0.495 ± 0.023 | 0.549 ± 0.039 | 0.045 ± 0.000 | 15.742 ± 0.233 |
| 200 | fixed_context | 100 | 3 | 1.000 ± 0.000 | 0.047 ± 0.025 | 1.000 ± 0.000 | 0.447 ± 0.021 | 0.796 ± 0.021 | 0.053 ± 0.000 | 31.239 ± 2.295 |
| 200 | fixed_context | 1000 | 3 | 1.000 ± 0.000 | 0.042 ± 0.028 | 1.000 ± 0.000 | 0.494 ± 0.023 | 0.645 ± 0.036 | 0.045 ± 0.000 | 12.902 ± 2.070 |

## 15. Illegal transition analysis

Every sample uses temperature one over the full vocabulary, and the actual generated history feeds subsequent predictions. Jumps of absolute size other than one are illegal. A path with zero in the first-event array is right-censored at the stated horizon. The survival curve reports the fraction with no illegal jumps through step t. Across completed maximum-horizon tasks, mean illegal rate is **0.031**, wrong terminal parity **0.481**, and terminal TV **0.545**. The corresponding simulator mean terminal TV is **0.039**, reflecting finite Monte Carlo sample size. These means characterize the available set of tasks.

On the same model and test-start pairs, the mean fraction of paths with any illegal move is **0.837** by T=100 and **0.989** by T=1000.

## 16. Comparing N=50 and N=100

The same categories of evaluation are available for both experiments. Vocabulary size, training length, and starting states differ between the designs. The observed differences combine these changes and the different amounts of state coverage.

| N | L | Context | Configurations × seeds | Balanced TV | Weighted TV | Input coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | variable_context | 15 | 0.646 ± 0.293 | 0.557 ± 0.339 | 0.424 ± 0.303 |
| 50 | 10 | fixed_context | 15 | 0.649 ± 0.288 | 0.559 ± 0.336 | 0.424 ± 0.303 |
| 50 | 100 | variable_context | 15 | 0.417 ± 0.196 | 0.108 ± 0.032 | 0.719 ± 0.164 |
| 50 | 100 | fixed_context | 15 | 0.416 ± 0.208 | 0.110 ± 0.044 | 0.719 ± 0.164 |
| 50 | 1000 | variable_context | 15 | 0.372 ± 0.164 | 0.081 ± 0.025 | 0.762 ± 0.140 |
| 50 | 1000 | fixed_context | 15 | 0.386 ± 0.183 | 0.093 ± 0.042 | 0.762 ± 0.140 |
| 100 | 200 | variable_context | 15 | 0.491 ± 0.236 | 0.223 ± 0.090 | 0.609 ± 0.224 |
| 100 | 200 | fixed_context | 15 | 0.493 ± 0.245 | 0.232 ± 0.103 | 0.609 ± 0.224 |

## 17. Computational performance

NVIDIA GeForce RTX 5070 Ti Laptop GPU · PyTorch 2.10.0+cu128 · torch.float64

| N | L | Context | ms/update | Seconds/full start (estimate) | Peak train MiB | Rolling logit error |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | variable_context | 6.75 | 1.10 | 16.730 | 2.78e-17 |
| 50 | 10 | fixed_context | 5.71 | 1.19 | 16.958 | 1.11e-16 |
| 50 | 100 | variable_context | 5.60 | 1.51 | 20.469 | 1.11e-16 |
| 50 | 100 | fixed_context | 11.14 | 1.22 | 17.938 | 1.11e-16 |
| 50 | 1000 | variable_context | 11.80 | 2.06 | 165.667 | 1.11e-16 |
| 50 | 1000 | fixed_context | 11.76 | 1.16 | 27.241 | 1.11e-16 |
| 100 | 200 | variable_context | 5.41 | 1.28 | 32.934 | 0.00e+00 |
| 100 | 200 | fixed_context | 11.42 | 1.10 | 20.414 | 0.00e+00 |

Estimated training hours / 训练估计小时数 · 0.29

Eager step-based rollout estimate / 逐步生成估计小时数 · 2.75

| N | L | Context | Eager seconds | Graph seconds | Graph setup seconds | Bitwise equal |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 10 | variable_context | 1.351 | 0.176 | 0.475 | ✓ |
| 50 | 10 | fixed_context | 1.239 | 0.194 | 0.029 | ✓ |
| 50 | 100 | variable_context | 1.338 | 0.597 | 0.027 | ✓ |
| 50 | 100 | fixed_context | 1.250 | 0.196 | 0.025 | ✓ |
| 50 | 1000 | variable_context | 2.956 | — | — | — |
| 50 | 1000 | fixed_context | 1.263 | 0.227 | 0.045 | ✓ |
| 100 | 200 | variable_context | 1.231 | 1.122 | 0.027 | ✓ |
| 100 | 200 | fixed_context | 1.233 | 0.213 | 0.035 | ✓ |

Whole-start generation projection / 整起点评估生成耗时估计 · 1.49 h

## 18. Discussion

Across saved single-state evaluations, the available-model mean of group-balanced TV is **0.999** on unseen input states and **0.185** on frequently observed states. Undefined group means are omitted. Across common probes, the mean gap to empirical transition counts on matched observed states is **0.171**. Alongside the history dispersion and boundary rollouts, these comparisons test whether good local fitting transfers to other states and histories.

Restricting this comparison to the **96** models containing both groups gives **0.999** on unseen states and **0.215** on frequently observed states.

## 19. Limitations

Training lengths change both token budget and computation. Shared weight initialization is matched within each L and context pair. Across lengths, the size of the canonical position table can change the initial draw for shared weights. Context changes the number of learned positional parameters and the range of histories evaluated. Disjoint training windows and a rolling generation context assign different absolute positions to some histories. History dispersion can reflect both earlier token identities and positions. Unseen inputs have no direct outgoing supervision. The threshold of 100 for the rare/observed split is descriptive and continuous counts are provided. Three seeds limit precision and the reported sample standard deviations describe variation between those seeds. Incomplete rollout coverage restricts claims about the full start-space.

## 20. Conclusions

Across matched N=50 configurations, L=1000 minus L=10 changes common-history balanced TV by **-0.268** on average. The uniform-start model minus the corresponding mean over fixed starts changes the same metric by **-0.514**. The paired seen/unseen comparison gives the largest coverage-specific error contrast. At the maximum horizon, **24,000 of 24,000** completed critical boundary trajectories had at least one illegal transition. The seed-level files support direct checks of how these results vary with L, the training start, and the available context.

[Dashboard](../index.html) · [Manifest](../experiment_manifest.json) · [Status](../experiment_status.json) · [Aggregated metrics](../aggregated_metrics.csv)
