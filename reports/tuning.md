# Hyperparameter search

_Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Random search scored by validation PR-AUC. Trial 0 is the hand-set default from `train.py`.

## hist_gradient_boosting

Best val PR-AUC 0.8859 (default 0.8126, +0.0733). Chosen: `{"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15, "min_samples_leaf": 10}`.

| Trial | Val PR-AUC | Seconds | Params |
|---|---|---|---|
| 7 | 0.8859 | 10.8 | `{"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15, "min_samples_leaf": 10}` |
| 6 | 0.8673 | 10.2 | `{"l2_regularization": 0.1, "learning_rate": 0.1, "max_iter": 600, "max_leaf_nodes": 31, "min_samples_leaf": 100}` |
| 11 | 0.8653 | 11.8 | `{"l2_regularization": 0.1, "learning_rate": 0.2, "max_iter": 600, "max_leaf_nodes": 15, "min_samples_leaf": 20}` |
| 10 | 0.8649 | 11.4 | `{"l2_regularization": 1.0, "learning_rate": 0.2, "max_iter": 1000, "max_leaf_nodes": 31, "min_samples_leaf": 100}` |
| 2 | 0.8557 | 9.1 | `{"l2_regularization": 0.0, "learning_rate": 0.2, "max_iter": 300, "max_leaf_nodes": 15, "min_samples_leaf": 50}` |
| 5 | 0.8478 | 9.8 | `{"l2_regularization": 1.0, "learning_rate": 0.1, "max_iter": 1000, "max_leaf_nodes": 31, "min_samples_leaf": 10}` |
| 1 | 0.8405 | 11.1 | `{"l2_regularization": 0.1, "learning_rate": 0.03, "max_iter": 600, "max_leaf_nodes": 127, "min_samples_leaf": 50}` |
| 9 | 0.8405 | 12.9 | `{"l2_regularization": 0.1, "learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 127, "min_samples_leaf": 50}` |
| 8 | 0.8378 | 13.8 | `{"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 600, "max_leaf_nodes": 127, "min_samples_leaf": 100}` |
| 3 | 0.8339 | 9.9 | `{"l2_regularization": 1.0, "learning_rate": 0.1, "max_iter": 1000, "max_leaf_nodes": 127, "min_samples_leaf": 50}` |
| 4 | 0.8227 | 9.0 | `{"l2_regularization": 1.0, "learning_rate": 0.2, "max_iter": 600, "max_leaf_nodes": 63, "min_samples_leaf": 10}` |
| 0 | 0.8126 | 9.2 | `default` |
| 12 | 0.7500 | 12.3 | `{"l2_regularization": 1.0, "learning_rate": 0.03, "max_iter": 1000, "max_leaf_nodes": 63, "min_samples_leaf": 10}` |
