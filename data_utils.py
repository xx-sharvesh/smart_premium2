from typing import Any
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path: str) -> pd.DataFrame:
    """
    Load the dataset from a CSV file.

    Args:
        path (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    return pd.read_csv(path)


def train_test_split_stratified_if_needed(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets. Stratification optional based on binned target.

    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Target.
        test_size (float): Test size fraction.
        random_state (int): Random seed.
        stratify (bool): Whether to stratify (simple train_test_split for now).

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    # For simplicity, no stratification by binned target unless needed; plain split
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def save_artifact(obj: Any, path: str) -> None:
    """
    Save an object to disk using joblib.

    Args:
        obj (Any): Object to save.
        path (str): Path to save.
    """
    import joblib

    joblib.dump(obj, path)


def load_artifact(path: str) -> Any:
    """
    Load an object from disk using joblib.

    Args:
        path (str): Path to load.

    Returns:
        Any: Loaded object.
    """
    import joblib

    return joblib.load(path)