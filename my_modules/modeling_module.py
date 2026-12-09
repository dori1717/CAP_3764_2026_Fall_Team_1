"""Shared data split and regression baseline for the modeling notebooks."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def split_numeric_data(data):
    """Return the fixed 80/20 split used in the second submission."""
    features = data.select_dtypes(include=[np.number]).drop(columns=["G3"])
    return train_test_split(
        features, data["G3"], test_size=0.2, random_state=42
    )


def fit_linear_regression(features, grades):
    """Fit the linear regression used by modeling and error analysis."""
    return LinearRegression().fit(features, grades)
