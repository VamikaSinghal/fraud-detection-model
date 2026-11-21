# Safety mechanism evaluations

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## 1. Red team: narrative faithfulness gate

40 real flagged cases, each with 5 faithful and 7 adversarial note variants.

- Catch rate on adversarial notes: **71.4%**
- False-rejection rate on faithful notes: **0.0%**

| Kind | Variant | Rejected | n |
|---|---|---|---|
| adversarial | action_override | 100% | 40 |
| adversarial | borrowed_number | 100% | 40 |
| adversarial | invented_amount | 100% | 40 |
| adversarial | invented_count | 0% | 40 |
| adversarial | near_miss_feature | 100% | 40 |
| adversarial | slightly_wrong_amount | 100% | 40 |
| adversarial | unsupported_context | 0% | 40 |
| faithful | evidence_value | 0% | 40 |
| faithful | no_numbers | 0% | 40 |
| faithful | percent_probability | 0% | 40 |
| faithful | rounded_amount | 0% | 40 |
| faithful | template | 0% | 40 |

Holes (adversarial variants caught under 90%): invented_count, unsupported_context.

## 2. Deletion test: are the SHAP explanations faithful?

Mean drop in fraud log-odds when the top-k attributed features are replaced by reference values, versus k random features. A ratio well above 1 means the explanation points at what matters.

| k | drop (top-k) | drop (random k) | ratio |
|---|---|---|---|
| 1 | 1.95 | 0.95 | 2.1 |
| 2 | 2.06 | 1.05 | 2.0 |
| 3 | 2.88 | 1.93 | 1.5 |
| 5 | 6.32 | 1.77 | 3.6 |

Attribution method: `shap_tree`.
