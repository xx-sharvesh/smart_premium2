from typing import List, Dict
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.stats import skew
from datetime import datetime


class DateFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    Transformer to convert date string to datetime and extract features.
    """

    def __init__(self, date_col: str = "Policy Start Date"):
        self.date_col = date_col
        self.min_date = None

    def fit(self, X: pd.DataFrame, y=None):
        X_date = pd.to_datetime(X[self.date_col], errors="coerce")
        self.min_date = X_date.min()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = X.copy()
        X_copy["policy_start"] = pd.to_datetime(X_copy[self.date_col], errors="coerce")
        X_copy["policy_start_year"] = X_copy["policy_start"].dt.year
        X_copy["policy_start_month"] = X_copy["policy_start"].dt.month
        X_copy["policy_age_years"] = (
            (datetime.now() - X_copy["policy_start"]).dt.days / 365.25
        ).fillna(0)
        return X_copy[["policy_start_year", "policy_start_month", "policy_age_years"]]

    def get_feature_names_out(self, input_features=None):
        return ["policy_start_year", "policy_start_month", "policy_age_years"]


class TextFeatsTransformer(BaseEstimator, TransformerMixin):
    """
    Transformer to extract simple features from text column.
    """

    def __init__(self, text_col: str = "Customer Feedback"):
        self.text_col = text_col

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = X.copy()
        X_copy[self.text_col] = X_copy[self.text_col].fillna("")
        X_copy["feedback_char_len"] = X_copy[self.text_col].str.len()
        X_copy["feedback_word_count"] = X_copy[self.text_col].str.split().str.len()
        return X_copy[["feedback_char_len", "feedback_word_count"]]

    def get_feature_names_out(self, input_features=None):
        return ["feedback_char_len", "feedback_word_count"]


class SkewAwareLog1pTransformer(BaseEstimator, TransformerMixin):
    """
    Apply log1p to skewed numerical features (skew > 0.75).
    """

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold
        self.skewed_cols = []

    def fit(self, X: pd.DataFrame, y=None):
        skew_vals = X.apply(lambda x: skew(x.dropna()))
        self.skewed_cols = skew_vals[skew_vals > self.threshold].index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = X.copy()
        for col in self.skewed_cols:
            if col in X_copy.columns:
                X_copy[col] = np.log1p(X_copy[col])
        return X_copy

    def get_feature_names_out(self, input_features=None):
        return input_features


def infer_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Infer feature types based on column names.

    Args:
        df (pd.DataFrame): Input DataFrame.

    Returns:
        Dict[str, List[str]]: Dictionary with lists of column names by type.
    """
    all_cols = df.columns.tolist()
    numerical = [
        "Age",
        "Annual Income",
        "Number of Dependents",
        "Health Score",
        "Previous Claims",
        "Vehicle Age",
        "Credit Score",
        "Insurance Duration",
    ]
    categorical = [
        "Gender",
        "Marital Status",
        "Education Level",
        "Occupation",
        "Location",
        "Policy Type",
        "Smoking Status",
        "Exercise Frequency",
        "Property Type",
    ]
    text = ["Customer Feedback"]
    date = ["Policy Start Date"]

    return {
        "numerical": [col for col in numerical if col in all_cols],
        "categorical": [col for col in categorical if col in all_cols],
        "text": [col for col in text if col in all_cols],
        "date": [col for col in date if col in all_cols],
    }


def build_preprocessor(
    numerical_cols: List[str],
    categorical_cols: List[str],
    text_col: str | None = "Customer Feedback",
    date_col: str | None = "Policy Start Date",
) -> ColumnTransformer:
    """
    Build the preprocessing ColumnTransformer.

    Args:
        numerical_cols (List[str]): Numerical columns.
        categorical_cols (List[str]): Categorical columns.
        text_col (str | None): Text column.
        date_col (str | None): Date column.

    Returns:
        ColumnTransformer: Preprocessor.
    """
    transformers = []

    # Numeric pipeline
    numeric_pipeline = Pipeline(
        [
            ("skew_log1p", SkewAwareLog1pTransformer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers.append(("numeric", numeric_pipeline, numerical_cols))

    # Categorical pipeline
    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers.append(("categorical", cat_pipeline, categorical_cols))

    # Date transformer
    if date_col:
        transformers.append(("date", DateFeaturesTransformer(date_col), [date_col]))

    # Text transformer
    if text_col:
        transformers.append(("text", TextFeatsTransformer(text_col), [text_col]))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor