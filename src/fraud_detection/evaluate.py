"""Tune the decision threshold on validation, then report test-set metrics and figures."""

# TODO (milestone 5):
#  - load saved model and val/test splits
#  - sweep thresholds on val, pick the one minimising
#      COST_FALSE_NEGATIVE * FN + COST_FALSE_POSITIVE * FP
#  - on test: precision, recall, f1, average_precision, roc_auc, confusion matrix
#  - save PR curve, ROC curve, confusion matrix, feature importance to config.FIGURES_DIR
#  - append a markdown row per model to config.RESULTS_PATH


def main():
    raise NotImplementedError("see TODO in evaluate.py")


if __name__ == "__main__":
    main()
