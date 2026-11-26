# Serving benchmark

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark. In-process FastAPI test client, single thread, model `hist_gradient_boosting`, attachments: calibrated, ensemble, ood_detector._

| Call | n | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| predict | 50 | 63.2 | 67.4 | 71.0 |
| predict + reasons | 50 | 87.9 | 98.5 | 122.4 |

| Batch size | Total ms | Per row ms | Rows / s |
|---|---|---|---|
| 10 | 64 | 6.43 | 155 |
| 100 | 68 | 0.68 | 1481 |
| 500 | 82 | 0.16 | 6084 |

A single decision with calibration, OOD check and ensemble disagreement takes 63 ms at the median; SHAP reasons add 25 ms, so reasons belong on the analyst's click, not in the hot path. Batching amortises feature engineering: 0.16 ms per row at 500 rows. These are application numbers; add network, auth and the process model of the deployment on top.
