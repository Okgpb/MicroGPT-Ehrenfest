# Phase 2 research snapshot

**{{MODE}}** · {{TRAINED}} / {{PLANNED}} trained models · {{CONDITIONAL}} conditional evaluations · {{ROLLOUTS}} / {{ROLLOUT_PLAN}} model–test-start rollouts. This snapshot contains {{TRANSITIONS}} generated transitions.

- Variable context had lower common-history state-balanced TV in {{VARIABLE_BETTER}} of {{MATCHED_CONTEXT}} matched model pairs.
- Among {{COVERAGE_PAIRS}} models with both input groups, mean single-state TV was {{PAIRED_UNSEEN_TV}} for unseen inputs and {{PAIRED_OBSERVED_TV}} for frequently observed inputs.
- MicroGPT minus the empirical count baseline averaged {{EMPIRICAL_DELTA}} TV on shared observed states in the common-history probe.
- In matched comparisons, extending L from 10 to 1000 at N=50 changed balanced TV by {{LENGTH_DELTA}}. Uniform starts minus the available fixed-start mean changed it by {{UNIFORM_DELTA}}.
- Across the completed critical boundary cases, {{BOUNDARY_FAILED}} of {{BOUNDARY_PATHS}} paths had an illegal move by the maximum horizon.
- The available maximum-horizon tasks averaged {{AVAILABLE_ILLEGAL}} illegal transitions, {{AVAILABLE_PARITY}} wrong terminal parity, and {{AVAILABLE_TERMINAL}} terminal TV. The finite-sample simulator averaged {{REFERENCE_TERMINAL}} terminal TV.
- On the same tasks, the fraction of trajectories with any illegal move averaged {{FRACTION_ILLEGAL_SHORT}} by T={{SHORT_HORIZON}} and {{FRACTION_ILLEGAL_LONG}} by T={{LONG_HORIZON}}.

[Dashboard](../index.html) · [English report](report_en.md) · [中文报告](report_zh.md) · [Status](../experiment_status.json)
