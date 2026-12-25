# Does earlier history matter to MicroGPT?

**The Markov property in the Ehrenfest urn · Task 2 · 60 matched checkpoints**

At a fixed current state, changing the penultimate token changed the next-state probabilities of every tested model. Uniform-start models had lower mean prediction error than their fixed-start counterparts in all 48 matched comparisons and lower mean sensitivity in 47. The distinction matters. The most consistent pair in the study assigned approximately 97% probability to the same impossible outcome under both histories.

## Methods

### Frozen cohort

We selected all 60 entries marked as used in Task 1 in the supplied checkpoint index. Each combination of urn size N ∈ {50, 100} and training walk length L ∈ {100, 1000} included four fixed starts (0, 0.4N, 0.8N, N) and one discrete uniform start over 0 through N. Each condition had training seeds 11, 17 and 29. The 30 additional L = 10 checkpoints and the earlier nine-checkpoint study were excluded. We did not rerun the start-state experiment.

The models have a single causal block of width 16, four attention heads, an untied output, learned token and absolute position embeddings and a 64-unit ReLU hidden layer. Each final checkpoint records 1,000 training updates and context length L. We verified checkpoint SHA-256 values against the handoff index, checked configuration, shape, precision and step, and strictly loaded the saved tensors into the shared MicroGPT implementation. All 60 parameter digests were distinct. We compared parameter digests before and after inference. There was no optimization.

The handoff included split hashes but omitted the trajectories. We reconstructed them in memory using the archived Phase 2B generator, original split seeds and budgets. All 180 split hashes matched the checkpoints. We counted training inputs at positions 0 through L−1 in each of 1,000 training walks, excluding the last target. The resulting counts sum to 1,000L per model including boundaries.

### Histories and distances

For every interior state x = 1, …, N−1, we supplied **h− = (x, x−1, x)** and **h+ = (x, x+1, x)**. Both use integer state tokens at positions 0, 1 and 2 without a beginning or end marker. Each history occupied an independent row of a fresh context. We evaluated the final position with CPU float64 and gradients disabled. Applying softmax directly to the logits at temperature 1 gave q− and q+. We retained every token from 0 through N without sampling, masking, parity correction or renormalization over legal states.

The exact row Pₓ assigns x/N to x−1, 1−x/N to x+1 and zero elsewhere. Total variation TV(p,q) is half the sum of absolute component differences over the full vocabulary. We calculated

- **D(x) = TV(q−, q+)**, the sensitivity to the changed token.
- **E(x) = [TV(q−, Pₓ) + TV(q+, Pₓ)] / 2**, the average prediction error.
- **M(x) = TV((q− + q+)/2, Pₓ)**, the error measured after averaging the distributions.

The two histories receive equal weight by design. E − M quantifies how much error averaging hides. M is supplementary throughout.

### Aggregation

Each checkpoint contributed 49 or 99 equally weighted states. We computed means and maxima within checkpoints, then reported the mean and sample SD (denominator 2) across three seeds for each of 20 conditions. Across conditions, each checkpoint receives equal weight unless we explicitly count state pairs. For each N, L and seed we compared the uniform checkpoint with four fixed checkpoints. These 48 contrasts reuse 12 uniform controls and are descriptive. Each uniform model is counted once in cohort means. We computed Spearman correlations over states within each model with average ranks for ties.

## Results

### Training start and prediction quality

Averaged over checkpoints, mean D was **0.01364 for uniform starts** and **0.03694 for fixed starts**. Mean E was **0.06395 and 0.53142**, respectively. The lone exception to the ordering of D was N = 50, L = 1000, seed 17. Starting training at 0 yielded D = 0.02198 compared with 0.02521 for uniform starts. For E, even the highest uniform checkpoint mean (0.07139) fell below the lowest fixed checkpoint mean (0.37402).

| N | L | Fixed D | Uniform D | Fixed E | Uniform E |
|---:|---:|---:|---:|---:|---:|
__COMPARISONS__

*Table 1. Each fixed entry averages four fixed starts and three seeds. Each uniform entry averages three seeds. All entries are means of within-checkpoint state means.*

For fixed starts, increasing L reduced mean E in each of the eight matched N and start conditions after averaging seeds. Mean D did not follow a consistent ordering. For instance, at N = 50 with start 20, mean D rose from 0.01618 to 0.04989 as E fell from 0.55606 to 0.48837. Walk length also changes the position table and total training tokens, so this contrast cannot isolate a mechanism.

![Statewise sensitivity and prediction error across four size and length combinations](figures/main.png)

*Figure 1. Top, D by state. Bottom, E by state. Each column holds N and L fixed. Color denotes training start and line style denotes seed. The [four-page atlas](figures/two_panel_atlas.pdf) enlarges each comparison to show one curve per checkpoint in each panel.*

![Seed variation and mean and maximum total variation](figures/start_summary.png)

*Figure 2. Each large dot represents the average of three seed-level statistics. Bars show sample SD and small dots show individual seeds. Full values are given in the appendix.*

### Comparing two histories at the center

At N = 50, L = 1000, training start 20, seed 11 and x = 25, changing the middle token reversed the preferred neighbor. This state appeared 112,370 times as a training input.

| History | Probability of 24 | Probability of 26 | All other states | TV to P₂₅ |
|---|---:|---:|---:|---:|
| (25, 24, 25) | 0.382492 | 0.615880 | 0.001628 | 0.117508 |
| (25, 26, 25) | 0.819105 | 0.175529 | 0.005366 | 0.324471 |
| Equal mixture | 0.600799 | 0.395704 | 0.003497 | 0.104296 |
| Exact row | 0.500000 | 0.500000 | 0 | 0 |

*Table 2. The largest observed E − M. Only the display combines the other 49 tokens. TV uses all 51 probabilities.*

Here D = 0.441465 and E = 0.220989. Averaging reduced the measured error by 0.116694. This was an extreme case. Across 4,440 pairs, E − M exceeded 10⁻¹² in 286 and exceeded 0.01 in 51. The pair-weighted mean gap was only 0.000416.

The largest D, 0.599088, occurred at N = 50, L = 1000, training start 0, seed 11 and x = 30. Despite 38,235 visits, the first history gave state 9 probability 0.547805. The second favored state 29 with probability 0.330692. Both E and M were 0.660160. A zero gap can coexist with strong history dependence when corresponding component errors have the same sign.

At the other extreme, the smallest D was 0.000073 at N = 100, L = 100, training start 0, seed 11 and x = 85. The model had never seen 85 as a training input. The two histories gave state 3 probabilities 0.970626 and 0.970602. Only 84 and 86 are possible, yielding E = 0.999998. Even uniform starts had local failures. At N = 100, L = 1000, seed 29, x = 99 had 11 training visits and E = 0.885193.

![Five examples of the complete predicted and exact distributions](figures/distributions.png)

*Figure 3. Selected extremes illustrate different failure modes. Each panel retains all next states. The [interactive dashboard](dashboard.html) provides a numerical table for every pair, including probabilities too small to see in the bars.*

### Training visits and the separation of D from E

Every checkpoint had a negative rank correlation between training input count and E. Pooling state pairs for this coverage summary, the 1,305 unseen cases had mean E = 0.99908. The 448 cases with 1–99 visits had mean E = 0.65443 and the 2,687 cases with at least 100 visits had mean E = 0.15724. All uniform checkpoints visited every interior state. These pooled bins differ in composition, and N = 100 contributes more states per model.

| Training starts | Models | ρ(count, D) | ρ(count, E) | ρ(D, E) |
|---|---:|---:|---:|---:|
| Fixed boundary, 0 or N | 24 | +0.357 | −0.794 | −0.255 |
| Fixed interior, 0.4N or 0.8N | 24 | −0.505 | −0.880 | +0.451 |
| Uniform | 12 | +0.132 | −0.406 | −0.033 |

*Table 3. Arithmetic means of within-checkpoint Spearman correlations. The boundary/interior split is descriptive and was examined after inspecting the statewise results.*

The direction of the count–D association reversed across the fixed groups. It was positive for 23 of 24 boundary-start models and negative for all 24 interior-start models. An unvisited state can attract nearly identical incorrect predictions. This helps explain why sparse coverage need not imply higher sensitivity.

![Input visits versus D and E for boundary, interior and uniform starts](figures/coverage.png)

*Figure 4. Horizontal positions use log(count + 1) and ticks show original counts. Each point represents a model and an interior state.*

## Interpretation

### What is irreducible for two fixed predictions?

For any common reference row R, the triangle inequality implies **[TV(q−,R) + TV(q+,R)] / 2 ≥ D/2**. Choosing R = (q− + q+)/2 attains equality. Thus D/2 is the smallest possible mean distance from this particular pair of predictions to a single shared row. Choosing R = Pₓ gives **D ≤ 2E**. Convexity gives M ≤ E, and applying the triangle inequality through the midpoint gives E ≤ M + D/2. Consequently 0 ≤ E − M ≤ D/2.

| Start group | Mean D/2 | Mean E − D/2 | Mean M |
|---|---:|---:|---:|
| Fixed | 0.018468 | 0.512953 | 0.531037 |
| Uniform | 0.006821 | 0.057131 | 0.063269 |

*Table 4. Each value averages checkpoint-level means. The excess above the pairwise bound is a geometric residual with no unique causal attribution.*

Most of the mean prediction error in both groups lies above this bound. The bound applies with both predictions held fixed. An exact predictor could have D = E = 0, and these results establish no positive lower limit on history sensitivity for other weights or model designs.

![D and its pairwise bound versus error and the observed averaging gap](figures/sensitivity_error.png)

*Figure 5. Dashed lines show the triangle bound in two equivalent scales. The third panel shows the gap E − M. Points at the bottom of that panel can still have appreciable D.*

### Check your interpretation

At the center c = N/2, a predictor that repeats the penultimate token gives q− = δ(c−1) and q+ = δ(c+1). The distributions are disjoint, so **D(c) = 1**. The exact distribution assigns half its mass to each neighbor. Each point mass has TV 1/2 from that law, giving **E(c) = 1/2**. Their average is exactly P_c, hence **M(c) = 0**. The average discards the association between each input history and its prediction. Even exact averaged transition rows cannot establish conditional independence. In the measured center example the preference switched in the direction opposite to copying.

### Does this support a parity shortcut?

All four fixed starts are even for both urn sizes. At absolute position 2, a true training path from a fixed start must occupy an even state. Grouping the same probes by current-state parity, the checkpoint-averaged odd-minus-even E contrast was +0.02290 for fixed starts and +0.00330 for uniform starts. The contrast was positive in 36 of 48 fixed checkpoints. The corresponding D contrasts were +0.00237 and +0.00041. These are unadjusted comparisons across distinct sets of states.

The error asymmetry is compatible with some use of position parity. Both histories at each x have identical parity at every position, so pure parity dependence could coexist with D = 0. Conversely, a change in the prediction within a pair cannot be explained solely by those parity labels. Coverage, start distribution and state identity also vary. This evidence is suggestive and cannot establish the internal mechanism of shortcut learning.

## Limitations

The test covers only two three-token histories per interior state, always with the first and final token equal. Even perfect agreement on these pairs would leave longer prefixes, different first tokens, later positions and boundary states untested. Nonzero D rules out exact history invariance on the tested inputs. It does not establish that the effect is large on typical generated trajectories. Most fixed-start probes begin away from the training start. Total counts pool all positions and do not measure prefix frequency. Three seeds per condition, shared controls and correlated neighboring states limit statistical inference. The study evaluates one width and two urn sizes. It provides no estimate of a universal irreducible effect.

## Verification and data

All 4,440 pairs satisfied D ≤ 2E. The minimum 2E − D was 0.00051342. All 8,880 predicted rows were finite and strictly positive. The largest normalization residual was 1.11 × 10⁻¹⁵. The largest absolute discrepancy against a single-history forward pass or a separate position–token lookup was 2.22 × 10⁻¹⁵, below the 10⁻¹² tolerance. Independent checks reproduced TV as one minus the sum of componentwise minima. [Numerical audit](results/validation.json) · [Tests](results/tests.txt) · [Checkpoints](results/manifest.json) · [Individual seeds](results/by_seed.csv)

## Appendix · Results by training condition

| N | L | Start | Mean D | Mean E | Maximum D | Maximum E |
|---:|---:|---|---:|---:|---:|---:|
__STARTS__

*Table A1. Mean ± sample SD across seeds. For the last two columns, the maximum is taken within each seed before aggregation. Values near unity are rounded. The [source table](results/by_start.csv) retains full precision.*
