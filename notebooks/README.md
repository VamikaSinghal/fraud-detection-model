Notebooks are numbered in the order they should be read:

1. `01_eda.ipynb` — class balance, fraud rate by transaction type, amount and balance distributions.
2. `02_features.ipynb` — motivate each engineered feature with a plot or a table.
3. `03_modeling.ipynb` — model comparison, threshold tuning, final figures.

Heavy logic lives in `src/fraud_detection/`; notebooks import it rather than re-implementing it.
