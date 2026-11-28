"""Multi-dataset benchmark: does the model's performance, and do the trust conclusions, survive a different
data-generating process?

Layout:
- `schema.py`    canonical transaction frame, feature schemas with fingerprints, the compatibility guard
- `registry.py`  dataset metadata and provenance (one `DatasetSpec` per dataset), availability
- `loaders.py`   download / generate / read each dataset into the canonical frame
- `handbook.py`  a re-implementation of the Fraud Detection Handbook's documented transaction simulator
- `features.py`  native features per dataset and the shared common schema
- `splits.py`    temporal, temporal-grouped and random splits with train / validation / calibration / test, frozen
- `metrics.py`   every evaluation metric the benchmark reports
- `runner.py`    within-dataset and cross-dataset experiments from a TOML config, with a reproducibility manifest
- `report.py`    reports/benchmark_datasets.md and reports/benchmark_transfer.md from the results
- `cli.py`       `fraud-benchmark list | download | run | report`
"""
