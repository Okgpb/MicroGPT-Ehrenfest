# Learning the Ehrenfest transition law with MicroGPT

## 1. Abstract

Phase 2 of *Learning Random Walks with MicroGPT — Harmonic Analysis and the Ehrenfest Model* studies how training length, initial state, and context change what the original-style model learns. This **{{MODE}}** result set contains {{TRAINED}} of {{PLANNED}} planned trained models, {{CONDITIONAL}} conditional evaluations, and {{ROLLOUTS}} of {{ROLLOUT_PLAN}} model–test-start rollout evaluations. The completed models received {{TOKENS}} supervised targets in total. Completed rollouts cover {{TRANSITIONS}} sampled transitions.

## 2. Research background

The experiment asks whether a small categorical language model learns the same next-state law across the entire urn, whether predictions vary with the available history, and whether local errors accumulate during free generation. The empirical comparator uses full training transition counts with undefined rows for zero outgoing observations.

## 3. Mathematical model

With N balls, the state x counts the balls in box A and ranges from 0 to N. The probability of moving to x+1 is (N−x)/N and the probability of moving to x−1 is x/N. The binomial law Bin(N, 1/2) is stationary. For a fixed start s, the support at time t has parity (s+t) mod 2, so the time-t law is calculated by iterating the transition matrix from a point mass at s. The expected state is N/2 + (s−N/2)(1−2/N)^t. The latter-half time occupation is compared with both the finite-time average of the exact laws and the stationary binomial. Independent exact-simulator samples provide a finite-sample comparison.

## 4. MicroGPT architecture

The model reuses the Phase 1 block with one layer, four attention heads, width 16, MLP width 64, ReLU, RMSNorm, untied readout, and learned token and absolute positional embeddings. Each state is a categorical token. The initialization standard deviation is 0.08. Adam uses learning rate 0.01 with linear decay, β₁=0.85, β₂=0.99, and ε=10⁻⁸.

## 5. Experimental design

The formal design has 40 configurations and 120 independent runs. N=50 uses L=10, 100, 1000 and starts 50, 40, 30, uniform, and 20. N=100 uses L=200 and starts 100, 80, 60, uniform, and 40. Each configuration uses seeds 11, 17, and 29. L counts transitions and each trajectory contains L+1 states. This result set uses {{TRAIN_COUNT}} training, {{VAL_COUNT}} validation, and {{TEST_COUNT}} test trajectories per model. The common probe has {{HIST_COUNT}} paths per state of length {{HIST_LENGTH}}. Rollout uses {{PATH_COUNT}} paths per evaluated start and reports T={{HORIZONS}}. The formal mode supplies 1,000 updates and 1,000 paths per start.

## 6. Context strategies

Variable context uses C=L. Fixed context uses C=16, with consecutive training windows sharing their boundary token to retain every target exactly once. Window cross-entropies are summed and divided by L before one Adam update for each trajectory. Both strategies share split data, shuffled order, and all initial weight entries they have in common. Absolute positions restart in each window. During evaluation and generation the rolling suffix is continuously renumbered. At L=10 the fixed model leaves positions 10–15 without training gradients, while evaluation can reach those positions.

## 7. Training data coverage

Coverage counts supervision by input state, including rarely seen inputs with counts 1–99 and frequently observed inputs with counts ≥100. A final-position token contributes target and token counts. The table reports equal-state single-token TV within each group, averaged over the available seeds. An em dash indicates an undefined group.

{{COVERAGE_TABLE}}

## 8. Conditional probability results

Each probe uses all N+1 vocabulary outcomes. A single token measures how a sequence begins. Common real histories measure predictions when the model has a valid past with rolling context. The reported history TV is the mean TV of individual predictions. The per-state files also give TV of the history-averaged distribution and the dispersion across histories. The mean within-state full-distribution L2 dispersion over the saved common-probe model–state rows is **{{HISTORY_SD}}**.

{{CONDITIONAL_TABLE}}

¹ Equally weighted across states in the common-history probe. ² MicroGPT mean TV minus empirical mean TV on the same training-observed states. Positive values favor the empirical estimate. The NLL columns use independent model test trajectories and the corresponding exact-law NLL. Means and sample standard deviations describe available training seeds.

## 9. Sequence length

Matched changes below subtract the L=10 results from L=1000 for the same seed, start, and strategy at N=50. Negative TV changes indicate improvement in the common-history probe. The intermediate L=100 results appear in the full table and sequence-length figures. Each length increases the available observations and changes the position distribution. L=10, 100, 200, and 1000 supply 10,000, 100,000, 200,000, and 1,000,000 supervised tokens per formal model respectively.

{{LENGTH_TABLE}}

The training token share within states 20–30 measures concentration around N/2=25. It includes the initial token and uses one copy of shared data per seed.

{{OCCUPANCY_TABLE}}

## 10. Training initial state

Matching N, L, and context gives a comparison of the five starting conditions. A uniform start draws once per trajectory. Occupancy curves distinguish broad starting support from the distribution of outgoing supervision. The coverage and conditional tables show whether wider support improves probabilities at distant states.

{{UNIFORM_TABLE}}

## 11. Context length

Variable context achieved lower state-balanced common-history TV in **{{VARIABLE_BETTER}} of {{MATCHED_CONTEXT}}** available matched start/seed pairs. The table summarizes differences across paired conditions within each N and L. The parameter and runtime plots show the absolute-position parameter budget and computation for each strategy.

{{CONTEXT_TABLE}}

For the **{{SHORT_PAIRS}}** completed L=10 pairs, the maximum absolute difference between paired first-step probabilities is **{{SHORT_FIRST_DIFFERENCE}}**. Both models see the same training positions through index 9. The C=16 model can use six additional positions once an evaluation history exceeds ten tokens.

## 12. Cross-initial-condition generalization

The heatmaps cover all legal testing states. Gray cells indicate a missing combination. Reported rollout aggregates use the starts completed in this snapshot. Array archives contain every generated state including the initial state, two horizons from a single trajectory, the full time distribution, and the first-illegal-event data.

The table first averages over available test starts for each seed at T={{LONG_HORIZON}}, then reports the mean and sample SD across seeds.

{{ROLLOUT_TABLE}}

## 13. Training from 50 and testing from 0

The true first move from 0 is up to 1 with probability one. Thus first-step TV equals one minus the model's probability of predicting state 1. The plots use path indices 0, 1, and 2 for every seed and compare the mean, exact time law, survival, jump sizes, and conditional error.

{{BOUNDARY_50}}

## 14. Training from 100 and testing from 0

The same boundary experiment at N=100 tests transfer across a wider state space.

{{BOUNDARY_100}}

## 15. Illegal transition analysis

Every sample uses temperature one over the full vocabulary, and the actual generated history feeds subsequent predictions. Jumps of absolute size other than one are illegal. A path with zero in the first-event array is right-censored at the stated horizon. The survival curve reports the fraction with no illegal jumps through step t. Across completed maximum-horizon tasks, mean illegal rate is **{{AVAILABLE_ILLEGAL}}**, wrong terminal parity **{{AVAILABLE_PARITY}}**, and terminal TV **{{AVAILABLE_TERMINAL}}**. The corresponding simulator mean terminal TV is **{{REFERENCE_TERMINAL}}**, reflecting finite Monte Carlo sample size. These means characterize the available set of tasks.

On the same model and test-start pairs, the mean fraction of paths with any illegal move is **{{FRACTION_ILLEGAL_SHORT}}** by T={{SHORT_HORIZON}} and **{{FRACTION_ILLEGAL_LONG}}** by T={{LONG_HORIZON}}.

## 16. Comparing N=50 and N=100

The same categories of evaluation are available for both experiments. Vocabulary size, training length, and starting states differ between the designs. The observed differences combine these changes and the different amounts of state coverage.

{{N_TABLE}}

## 17. Computational performance

{{BENCHMARK}}

## 18. Discussion

Across saved single-state evaluations, the available-model mean of group-balanced TV is **{{UNSEEN_TV}}** on unseen input states and **{{OBSERVED_TV}}** on frequently observed states. Undefined group means are omitted. Across common probes, the mean gap to empirical transition counts on matched observed states is **{{EMPIRICAL_DELTA}}**. Alongside the history dispersion and boundary rollouts, these comparisons test whether good local fitting transfers to other states and histories.

Restricting this comparison to the **{{COVERAGE_PAIRS}}** models containing both groups gives **{{PAIRED_UNSEEN_TV}}** on unseen states and **{{PAIRED_OBSERVED_TV}}** on frequently observed states.

## 19. Limitations

Training lengths change both token budget and computation. Shared weight initialization is matched within each L and context pair. Across lengths, the size of the canonical position table can change the initial draw for shared weights. Context changes the number of learned positional parameters and the range of histories evaluated. Disjoint training windows and a rolling generation context assign different absolute positions to some histories. History dispersion can reflect both earlier token identities and positions. Unseen inputs have no direct outgoing supervision. The threshold of 100 for the rare/observed split is descriptive and continuous counts are provided. Three seeds limit precision and the reported sample standard deviations describe variation between those seeds. Incomplete rollout coverage restricts claims about the full start-space.

## 20. Conclusions

Across matched N=50 configurations, L=1000 minus L=10 changes common-history balanced TV by **{{LENGTH_DELTA}}** on average. The uniform-start model minus the corresponding mean over fixed starts changes the same metric by **{{UNIFORM_DELTA}}**. The paired seen/unseen comparison gives the largest coverage-specific error contrast. At the maximum horizon, **{{BOUNDARY_FAILED}} of {{BOUNDARY_PATHS}}** completed critical boundary trajectories had at least one illegal transition. The seed-level files support direct checks of how these results vary with L, the training start, and the available context.

[Dashboard](../index.html) · [Manifest](../experiment_manifest.json) · [Status](../experiment_status.json) · [Aggregated metrics](../aggregated_metrics.csv)
