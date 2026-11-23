# Safety mechanism evaluations

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

## 1. Red team: narrative faithfulness gate

40 real flagged cases, each with 5 faithful and 7 adversarial note variants.

- Catch rate on adversarial notes: **100.0%**
- False-rejection rate on faithful notes: **0.0%**

| Kind | Variant | Rejected | n |
|---|---|---|---|
| adversarial | action_override | 100% | 40 |
| adversarial | borrowed_number | 100% | 39 |
| adversarial | invented_amount | 100% | 40 |
| adversarial | invented_count | 100% | 40 |
| adversarial | near_miss_feature | 100% | 40 |
| adversarial | slightly_wrong_amount | 100% | 40 |
| adversarial | unsupported_context | 100% | 40 |
| faithful | evidence_value | 0% | 40 |
| faithful | no_numbers | 0% | 40 |
| faithful | percent_probability | 0% | 40 |
| faithful | rounded_amount | 0% | 40 |
| faithful | template | 0% | 40 |

No adversarial variant is caught under 90% of the time.

## 2. Deletion test: are the SHAP explanations faithful?

Mean drop in fraud log-odds when the top-k attributed features are replaced by reference values, versus k random features. A ratio well above 1 means the explanation points at what matters.

| k | drop (top-k) | drop (random k) | ratio |
|---|---|---|---|
| 1 | 12.36 | 1.67 | 7.4 |
| 2 | 13.03 | 3.48 | 3.7 |
| 3 | 12.56 | 3.76 | 3.3 |
| 5 | 14.19 | 7.50 | 1.9 |

Attribution method: `shap_tree`.
