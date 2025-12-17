import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

from data_utils import load_data, load_artifact
from model_utils import evaluate_model


def main(data_path: str = "train.csv", model_path: str = "models/final_pipeline.pkl") -> None:
    """
    Evaluate the model on test data.

    Args:
        data_path (str): Path to data.
        model_path (str): Path to saved pipeline.
    """
    df = load_data(data_path)
    target = "Premium Amount"
    X = df.drop(columns=[target])
    y = df[target]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = load_artifact(model_path)
    y_pred = pipeline.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    print("Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SmartPremium model.")
    parser.add_argument("--data_path", type=str, default="train.csv", help="Path to data.")
    parser.add_argument("--model_path", type=str, default="models/final_pipeline.pkl", help="Path to model.")
    args = parser.parse_args()

    main(data_path=args.data_path, model_path=args.model_path)