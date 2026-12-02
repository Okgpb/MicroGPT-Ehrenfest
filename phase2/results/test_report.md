# Phase 2 validation report

The complete suite passed **18 / 18** tests in **31.632 seconds** on the recorded Windows machine. The run included the CUDA Float64 check, bitwise eager/graph rollout equivalence, and the Phase 1 command-line regression. [Test log](test_suite.log)

| Area | Verified behavior |
| --- | --- |
| Mathematics | Transition rows and boundary moves, stationary distribution, period two, and expected occupancy |
| Data | Complete design, split seeds, simulation legality, uniform start support, dataset sharing, and shared prefixes by L |
| Context | Full variable context, fixed context windows with a final partial window, exact target coverage, normalized loss and one Adam update |
| Model | Shared weights and positional prefix, causal attention, vocabulary normalization, checkpoint restoration, shifted-position lookup, CUDA Float64 logits and gradients |
| Evaluation | Full-vocabulary TV and illegal mass, empirical undefined rows, unseen probes, naive rolling equivalence, illegal jumps, parity with compact storage, right censoring, and resumed metric equality |
| Execution | Durable status writes under Windows file sharing, Phase 1 training and four-panel plotting |

The data and artifact audit verified 8 synthetic models, 8 conditional evaluations, and all 56 synthetic test-start rollouts. It also verified 6 representative GPU pilot models, 6 conditional evaluations, and the 6 selected boundary rollouts. The pilot used 24 training trajectories and 64 generated trajectories per evaluated start. [Local archive notes](../ARCHIVE.md)

A separate CPU integration run passed with the bounded archive writer. It generated and audited three test starts, then resumed the same selection and verified that the existing metrics files were left intact.

The final formal audit found zero errors across 120 checkpoints, 120 conditional evaluations, 7,620 model–test-start rollouts, and 152 distinct simulator references. It verified shared initial weights for 60 paired runs, 90 shared-prefix splits, and both common history datasets. A separate output check validated 15,240 distinct horizon-level CSV rows and 458 PNG files. The offline dashboard passed filter, pagination, and local-link checks. [Formal integrity audit](formal/integrity_audit.json)

The pilot exposed integer overflow when adding the 1,000-step horizon to a compact uint8 initial state. The parity computation now reduces both terms modulo two before adding them. A separate benchmark export hit a NumPy integer serialization error, fixed by converting sampled context lengths to Python integers. Formal training resumed after a transient Windows status-file sharing error. The retry now has a dedicated test.

```powershell
python -m unittest discover -s phase2/tests -v
python -m phase2.verify --mode smoke
python -m phase2.verify --mode pilot
python -m phase2.verify
```
