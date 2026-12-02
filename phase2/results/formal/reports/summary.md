# Phase 2 research snapshot

**FORMAL** · 120 / 120 trained models · 120 conditional evaluations · 7620 / 7620 model–test-start rollouts. This snapshot contains 7,620,000,000 generated transitions.

- Variable context had lower common-history state-balanced TV in 35 of 60 matched model pairs.
- Among 96 models with both input groups, mean single-state TV was 0.999 for unseen inputs and 0.215 for frequently observed inputs.
- MicroGPT minus the empirical count baseline averaged 0.171 TV on shared observed states in the common-history probe.
- In matched comparisons, extending L from 10 to 1000 at N=50 changed balanced TV by -0.268. Uniform starts minus the available fixed-start mean changed it by -0.514.
- Across the completed critical boundary cases, 24,000 of 24,000 paths had an illegal move by the maximum horizon.
- The available maximum-horizon tasks averaged 0.031 illegal transitions, 0.481 wrong terminal parity, and 0.545 terminal TV. The finite-sample simulator averaged 0.039 terminal TV.
- On the same tasks, the fraction of trajectories with any illegal move averaged 0.837 by T=100 and 0.989 by T=1000.

[Dashboard](../index.html) · [English report](report_en.md) · [中文报告](report_zh.md) · [Status](../experiment_status.json)
