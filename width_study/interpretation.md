## What width changed in this run

Increasing d from 16 to 24 reduced conditional TV and the illegal step rate in all six matched training blocks. The terminal effect depended on training starts. With uniform starts, all three terminal changes favored d=24, ranging from −0.0469 to −0.0445. With fixed starts, terminal TV improved by only 0.0059 on average. Seed 11 worsened by 0.0120 while seeds 17 and 29 improved by 0.0242 and 0.0056.

### Coverage determines where errors remain

Fixed training covered an average 83.0% of input states. From d=16 to 24, common-history TV for frequent states improved from 0.1376 to 0.1120. Unseen-state TV remained above 0.999. The larger model still assigned very little probability to the correct neighbor of an unseen state. The asymmetry also appears in the d=24 directional errors. Mean absolute upward error was 0.267, compared with 0.095 downward. The fixed arm starts at the upper boundary and provides few low-state examples.

Uniform training visited all 51 states. Its largest benefits were concentrated in sparsely observed regions. From d=16 to 24, rare-state TV fell from 0.2163 to 0.0967, while frequent-state TV changed from 0.0557 to 0.0521. Mean boundary error fell from 0.4562 to 0.1696. The mean worst-start terminal TV dropped from 0.4807 to 0.3352. This pattern helps explain why a modest improvement in test NLL can accompany a much larger gain on a state-balanced evaluation. Test NLL weights frequent states heavily and its underlying distribution differs across arms.

### The parity shortcut persists under fixed training

The fixed-arm absolute gap at T=1,000 was smallest at d=16 (0.6977). It rose to 0.7318 at d=20 and 0.7337 at d=24. From d=16 to 24, mean TV for even starts improved from 0.1338 to 0.1102, while odd-start TV worsened from 0.8315 to 0.8440. Averaging across starts hides these opposing changes. The adjacent-state comparison among frequent states still gives a gap of 0.7129 at d=24. Rare edge states alone cannot account for the stripes. Because state parity alternates deterministically with position when all paths start at 50, a model can exploit position in training. The results are consistent with that explanation, without identifying which internal features were used.

Uniform d=24 reduced the mean absolute gap to 0.0030, yet 21.60% of terminal samples had wrong parity. A small gap measures agreement in error across start groups. It can coexist with inaccurate generation in both groups.

### Illegal steps accumulate over a long horizon

At d=24 the uniform arm's illegal step rate was only 0.1543%, yet 76.49% of paths had at least one illegal transition by step 1,000. Fixed training reached 92.54%. The mean initial legal prefix length improved from 370 to 464 steps for uniform training and from 132 to 192 for fixed training when widening from 16 to 24. These are improvements in survival, with substantial residual risk.

For uniform d=24, terminal TV rose from 0.1051 at 100 steps to 0.2194 at 1,000. The exact sampler stayed near 0.035 at both horizons. At 1,000 steps the residual TV was only 0.0034. Most terminal discrepancy is accounted for by probability on the wrong parity class. An illegal jump need not break parity, and a later jump can restore parity, so the path failure and terminal parity rates answer different questions. Mean-path RMSE in this arm nearly plateaued from d=20 to 24 (0.342 to 0.340). Occupation TV was lowest at d=16 among the four uniform means, illustrating that endpoint gains do not extend uniformly to every measure.

### The practical choice depends on sampling cost

The d=24 model has 33,360 parameters, 61.1% more than d=16. Measured mean optimizer time stayed near 8.8–9.0 seconds per model. In contrast, generation slowed from about 345,000 to 272,000 transitions per second. Peak rollout allocation rose from about 568 to 828 MiB. With 51 million generated transitions per model, sampling dominated this study's compute budget. Latency includes device and framework effects, so equal-looking fit times do not establish equal computational work.

Under uniform training, d=20 delivered about 72% of the conditional TV gain and 67% of the terminal TV gain from d=16 to d=24 while retaining about 95% of baseline generation throughput. It is a plausible compromise for this GPU. For the lowest observed uniform terminal TV, d=24 remains attractive. Fixed training showed diminishing conditional gains of 0.0259, 0.0177 and 0.0066 across successive increments. Its long-horizon terminal gains beyond d=16 were small and varied by seed. A finite optimum under a cost constraint is plausible when additional parameters improve already frequent states only slightly or leave missing coverage and position shortcuts unresolved. The tested widths do not locate a universal optimum.
