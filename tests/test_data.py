import pandas as pd

from fraud_detection.data import split


def test_split_sizes_and_stratification():
    df = pd.DataFrame({"x": range(1000), "isFraud": [1 if i % 10 == 0 else 0 for i in range(1000)]})
    train, val, test = split(df)
    assert len(train) == 700 and len(val) == 150 and len(test) == 150
    for part in (train, val, test):
        assert abs(part["isFraud"].mean() - 0.10) < 0.02
