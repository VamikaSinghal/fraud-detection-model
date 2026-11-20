"""Train Logistic Regression, Random Forest and XGBoost on the same splits; save the best by val PR-AUC."""

# TODO (milestone 3-4):
#  - load train/val parquet, run features.engineer + to_matrix
#  - LogisticRegression(class_weight="balanced") on a StandardScaler pipeline
#  - RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", n_jobs=-1)
#  - XGBClassifier(scale_pos_weight=neg/pos, early_stopping_rounds=50, eval_metric="aucpr")
#  - small RandomizedSearchCV on validation only; log average_precision for each model
#  - joblib.dump best model + feature column order to config.MODELS_DIR


def main():
    raise NotImplementedError("see TODO in train.py")


if __name__ == "__main__":
    main()
