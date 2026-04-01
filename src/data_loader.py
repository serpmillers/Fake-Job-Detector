import pandas as pd
import os


def load_data(path='data/raw/fake_job_postings.csv'):
    """
    Load the fake job postings dataset.

    Parameters:
    -----------
    path : str
        Path to the CSV file

    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please download from Kaggle: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction "
            "and place fake_job_postings.csv in data/raw/"
        )

    df = pd.read_csv(path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nTarget distribution:")
    print(df['fraudulent'].value_counts())
    print(f"\nTarget distribution (normalized):")
    print(df['fraudulent'].value_counts(normalize=True))

    return df


if __name__ == "__main__":
    # Quick test
    df = load_data()
    print("\nFirst few rows:")
    print(df.head())