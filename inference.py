from typing import Any, Dict
import pandas as pd

from data_utils import load_artifact


def load_pipeline(path: str = "models/final_pipeline.pkl") -> Any:
    """
    Load the saved pipeline.

    Args:
        path (str): Path to pipeline.

    Returns:
        Any: Loaded pipeline.
    """
    return load_artifact(path)


def predict_one(input_dict: Dict[str, Any], pipeline: Any) -> float:
    """
    Predict premium for a single input.

    Args:
        input_dict (Dict[str, Any]): Input features.
        pipeline (Any): Loaded pipeline.

    Returns:
        float: Predicted premium.
    """
    input_df = pd.DataFrame([input_dict])
    pred = pipeline.predict(input_df)[0]
    return float(pred)