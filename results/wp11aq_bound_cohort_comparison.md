# WP11aq comparison — PASS

`frozen_24_job_cohort_gate_passed_holdout_closed`

24 jobs · 12 matched pairs · WP8 closed

| Cohort criterion | Observed | Required | Result |
|---|---:|---:|---|
| pooled_full_joint_wins | 12/12 | ≥ 10/12 | PASS |
| pooled_simultaneous_modes | 12/12 | ≥ 10/12 | PASS |
| All cases | 3/3 | 3/3 | PASS |

## crowded_18 (index 36) — PASS

Paired full-joint TV wins 4/4 · simultaneous modes 4/4 · median CPU ratio 0.9084

| Criterion | Result |
|---|---|
| cost | PASS |
| paired_full_joint_wins | PASS |
| absolute_targets | PASS |
| other_guardrails | PASS |
| absolute_cell | PASS |
| relative_full_joint | PASS |
| replicated_modes | PASS |
| median_cost | PASS |

| Median | Control | Candidate | Change |
|---|---:|---:|---:|
| full_joint_tv | 0.123107 | 0.0693677 | -0.0537391 |
| band_by_sixth_tv | 0.0665378 | 0.0270252 | -0.0395126 |
| maximum_alive_band_error | 0.0622087 | 0.0202165 | -0.0419922 |
| alive_total_tv | 0.090581 | 0.0323776 | -0.0582034 |
| maximum_joint_cell_error | 0.019499 | 0.0103282 | -0.00917084 |
| sixth_clutter_mean_absolute_error | 0.0185547 | 0.0109863 | -0.00756836 |
| last_clutter_mean_absolute_error | 0.0550567 | 0.0191681 | -0.0358887 |

| Seed | CPU ratio | Simultaneous modes |
|---|---:|---|
| 1800 | 0.77769 | PASS |
| 1801 | 1.0515 | PASS |
| 1802 | 0.74849 | PASS |
| 1803 | 0.91365 | PASS |

## crowded_19_first (index 207) — PASS

Paired full-joint TV wins 4/4 · simultaneous modes 4/4 · median CPU ratio 1.1759

| Criterion | Result |
|---|---|
| cost | PASS |
| paired_full_joint_wins | PASS |
| absolute_targets | PASS |
| other_guardrails | PASS |
| absolute_cell | PASS |
| relative_full_joint | PASS |
| replicated_modes | PASS |
| median_cost | PASS |

| Median | Control | Candidate | Change |
|---|---:|---:|---:|
| full_joint_tv | 0.157705 | 0.0837644 | -0.0739401 |
| band_by_sixth_tv | 0.0866657 | 0.0340831 | -0.0525827 |
| maximum_alive_band_error | 0.0857662 | 0.025926 | -0.0598402 |
| alive_total_tv | 0.122461 | 0.0502424 | -0.0722186 |
| maximum_joint_cell_error | 0.0318334 | 0.0123025 | -0.0195309 |
| sixth_clutter_mean_absolute_error | 0.0224609 | 0.0148926 | -0.00756836 |
| last_clutter_mean_absolute_error | 0.0231759 | 0.0219901 | -0.00118574 |

| Seed | CPU ratio | Simultaneous modes |
|---|---:|---|
| 1810 | 1.001 | PASS |
| 1811 | 1.2642 | PASS |
| 1812 | 1.1447 | PASS |
| 1813 | 1.2193 | PASS |

## crowded_19_second (index 9) — PASS

Paired full-joint TV wins 4/4 · simultaneous modes 4/4 · median CPU ratio 0.96872

| Criterion | Result |
|---|---|
| cost | PASS |
| paired_full_joint_wins | PASS |
| absolute_targets | PASS |
| other_guardrails | PASS |
| absolute_cell | PASS |
| relative_full_joint | PASS |
| replicated_modes | PASS |
| median_cost | PASS |

| Median | Control | Candidate | Change |
|---|---:|---:|---:|
| full_joint_tv | 0.188518 | 0.0822099 | -0.106308 |
| band_by_sixth_tv | 0.160829 | 0.0511754 | -0.109653 |
| maximum_alive_band_error | 0.159016 | 0.0260571 | -0.132959 |
| alive_total_tv | 0.16646 | 0.0390074 | -0.127453 |
| maximum_joint_cell_error | 0.0370342 | 0.0190061 | -0.0180281 |
| sixth_clutter_mean_absolute_error | 0.0466309 | 0.0292969 | -0.017334 |
| last_clutter_mean_absolute_error | 0.0249023 | 0.00952148 | -0.0153809 |

| Seed | CPU ratio | Simultaneous modes |
|---|---:|---|
| 1820 | 0.99061 | PASS |
| 1821 | 0.94332 | PASS |
| 1822 | 0.97063 | PASS |
| 1823 | 1.0115 | PASS |

## Frozen per-case limits

```json
{
  "full_joint_tv_wins_at_least": 3,
  "median_full_joint_tv_at_most": 0.12,
  "median_full_joint_tv_over_control_at_most": 0.9,
  "median_band_by_sixth_tv_at_most": 0.1,
  "median_maximum_alive_band_error_at_most": 0.08,
  "median_maximum_joint_cell_error_at_most": 0.04,
  "median_regression_each_other_metric_at_most": 0.02,
  "simultaneous_mode_runs_at_least": 3,
  "per_run_mode_limits": {
    "band_by_sixth_tv": 0.1,
    "maximum_alive_band_error": 0.08,
    "sixth_clutter_one_absolute_error": 0.06,
    "last_clutter_one_absolute_error": 0.06
  },
  "each_candidate_over_control_cpu_at_most": 1.5,
  "candidate_median_over_control_cpu_at_most": 1.25
}
```

Protocol SHA-256 `402f96cf867a16ea584bab9586443e93e75d50bc29c54b46be3442058b187273`
