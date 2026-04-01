"""
Preprocessing Pipeline for Fake Job Posting Detection
Author: Snehil (Data Engineer)
Lectures: 04 (Feature Representation), 05 (Normalization), 06 (Train/Test Split)

This module handles:
- Text cleaning and preprocessing
- TF-IDF vectorization with dimensionality control
- Categorical one-hot encoding
- Train/test split (stratified)
- Feature matrix combination
"""

import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix
import joblib
import os


def clean_text(text):
    """
    Clean raw text by lowercasing, removing HTML, punctuation, and normalizing whitespace.

    Parameters:
    -----------
    text : str or float
        Raw input text (NaN handled as empty string)

    Returns:
    --------
    str
        Cleaned lowercase text with only letters and spaces
    """
    if pd.isna(text):
        return ""

    # Convert to string and lowercase
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # Remove URLs (optional, but common in job posts)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove punctuation and special characters, keep only letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Normalize whitespace: collapse multiple spaces into one
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def combine_text_fields(row, text_columns=None):
    """
    Combine multiple text columns into a single string.

    Parameters:
    -----------
    row : pd.Series
        A row from the dataframe
    text_columns : list
        List of column names to combine

    Returns:
    --------
    str
        Concatenated text
    """
    if text_columns is None:
        text_columns = ['title', 'description', 'requirements', 'company_profile']

    combined_parts = []
    for col in text_columns:
        if col in row and pd.notna(row[col]):
            combined_parts.append(str(row[col]))

    return ' '.join(combined_parts)


def create_preprocessing_pipeline(df, test_size=0.30, random_state=42, save_artifacts=True):
    """
    Complete preprocessing pipeline: clean text, vectorize, encode categoricals, split.

    Lecture Justifications:
    - TF-IDF (Lecture 05): Downweights common words, captures importance
    - max_features=5000 (Lecture 04: Curse of Dimensionality): Controls vocabulary size
    - min_df=5 (Lecture 05): Filters typos and extremely rare words
    - ngram_range=(1,2): Captures unigrams and bigrams (phrases like "wire transfer")

    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset with features and 'fraudulent' target
    test_size : float
        Proportion for test split (default 0.30)
    random_state : int
        Random seed for reproducibility
    save_artifacts : bool
        Save vectorizer and encoder to disk for later use

    Returns:
    --------
    tuple
        (X_train_processed, X_test_processed, y_train, y_test, vectorizer, encoder)
    """
    print("=" * 60)
    print("STARTING PREPROCESSING PIPELINE")
    print("=" * 60)

    # 1. Separate features and target
    print("\n1. Separating features and target...")
    X = df.drop(columns=['fraudulent'])
    y = df['fraudulent']
    print(f"   Features shape: {X.shape}")
    print(f"   Target distribution: {y.value_counts(normalize=True).to_dict()}")

    # 2. Create combined text column
    print("\n2. Combining text fields (title + description + requirements + company_profile)...")
    X['combined_text'] = X.apply(combine_text_fields, axis=1)
    print(f"   Example combined text (first 200 chars):")
    print(f"   {X['combined_text'].iloc[0][:200]}...")

    # 3. Train/test split (STRATIFIED - Lecture 06)
    print("\n3. Stratified train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,  # CRITICAL: Maintain fraud rate in both sets
        random_state=random_state
    )
    print(f"   Train set: {len(X_train)} samples")
    print(f"   Test set: {len(X_test)} samples")
    print(f"   Train fraud %: {y_train.mean()*100:.2f}%")
    print(f"   Test fraud %: {y_test.mean()*100:.2f}%")

    # 4. Text vectorization with TF-IDF (Lecture 05)
    print("\n4. TF-IDF vectorization (Lecture 05)...")
    vectorizer = TfidfVectorizer(
        max_features=5000,      # Control dimensionality (Lecture 04)
        min_df=5,               # Filter typos and noise (Lecture 05)
        max_df=0.7,             # Remove overly common words
        ngram_range=(1, 2),     # Include bigrams for context
        stop_words='english',   # Remove English stopwords
        dtype=np.float32,       # Memory efficiency
        sublinear_tf=True       # Use 1+log(tf) to reduce impact of very frequent words
    )

    # Fit on train only, transform both
    print("   Fitting TF-IDF on training text...")
    X_train_tfidf = vectorizer.fit_transform(X_train['combined_text'])
    print(f"   TF-IDF matrix shape (train): {X_train_tfidf.shape}")
    print(f"   Sparsity: {1 - X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.2%}")

    X_test_tfidf = vectorizer.transform(X_test['combined_text'])
    print(f"   TF-IDF matrix shape (test): {X_test_tfidf.shape}")

    # Get feature names for later interpretability
    feature_names = vectorizer.get_feature_names_out()
    print(f"   Vocabulary size: {len(feature_names)} words/phrases")

    # 5. Categorical encoding (One-Hot)
    print("\n5. One-hot encoding categorical features...")
    categorical_columns = [
        'location', 'department', 'employment_type',
        'required_experience', 'industry'
    ]

    # Check which columns actually exist
    cat_cols_present = [col for col in categorical_columns if col in X_train.columns]
    print(f"   Categorical columns to encode: {cat_cols_present}")

    # Fill missing with 'Unknown'
    X_train_cat = X_train[cat_cols_present].fillna('Unknown')
    X_test_cat = X_test[cat_cols_present].fillna('Unknown')

    encoder = OneHotEncoder(
        handle_unknown='ignore',  # Handle unseen categories in test
        sparse_output=False,      # Return dense array
        dtype=int
    )

    X_train_cat_encoded = encoder.fit_transform(X_train_cat)
    X_test_cat_encoded = encoder.transform(X_test_cat)

    print(f"   Categorical feature dimension: {X_train_cat_encoded.shape[1]}")
    print(f"   Example: {len(cat_cols_present)} columns → {X_train_cat_encoded.shape[1]} one-hot features")

    # 6. Combine TF-IDF + categorical features
    print("\n6. Combining TF-IDF and categorical features...")
    # Convert categorical to sparse if TF-IDF is sparse
    if hasattr(X_train_tfidf, 'toarray'):
        X_train_cat_sparse = csr_matrix(X_train_cat_encoded)
        X_test_cat_sparse = csr_matrix(X_test_cat_encoded)
    else:
        X_train_cat_sparse = X_train_cat_encoded
        X_test_cat_sparse = X_test_cat_encoded

    X_train_combined = hstack([X_train_tfidf, X_train_cat_sparse])
    X_test_combined = hstack([X_test_tfidf, X_test_cat_sparse])

    print(f"   Final feature matrix shape (train): {X_train_combined.shape}")
    print(f"   Final feature matrix shape (test): {X_test_combined.shape}")
    print(f"   Total features: {X_train_combined.shape[1]}")

    # 7. Save artifacts if requested
    if save_artifacts:
        print("\n7. Saving preprocessing artifacts...")
        os.makedirs('models', exist_ok=True)
        os.makedirs('data/processed', exist_ok=True)

        joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
        print("   Saved: models/tfidf_vectorizer.pkl")

        joblib.dump(encoder, 'models/cat_encoder.pkl')
        print("   Saved: models/cat_encoder.pkl")

        joblib.dump(X_train_combined, 'data/processed/X_train.pkl')
        joblib.dump(X_test_combined, 'data/processed/X_test.pkl')
        joblib.dump(y_train, 'data/processed/y_train.pkl')
        joblib.dump(y_test, 'data/processed/y_test.pkl')
        print("   Saved: data/processed/X_train.pkl, X_test.pkl, y_train.pkl, y_test.pkl")

        # Save feature names for later interpretability
        feature_names_path = 'models/feature_names.pkl'
        joblib.dump(feature_names, feature_names_path)
        print(f"   Saved: {feature_names_path}")

    print("\n" + "=" * 60)
    print("PREPROCESSING PIPELINE COMPLETE")
    print("=" * 60)

    return X_train_combined, X_test_combined, y_train, y_test, vectorizer, encoder


def load_preprocessed_data():
    """
    Load preprocessed data if pipeline already run.

    Returns:
    --------
    tuple or None
        (X_train, X_test, y_train, y_test, vectorizer, encoder) if exists
    """
    try:
        X_train = joblib.load('data/processed/X_train.pkl')
        X_test = joblib.load('data/processed/X_test.pkl')
        y_train = joblib.load('data/processed/y_train.pkl')
        y_test = joblib.load('data/processed/y_test.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        encoder = joblib.load('models/cat_encoder.pkl')

        print("✅ Loaded preprocessed data from disk")
        return X_train, X_test, y_train, y_test, vectorizer, encoder
    except FileNotFoundError as e:
        print(f"❌ Preprocessed data not found: {e}")
        print("   Please run create_preprocessing_pipeline() first")
        return None


def preprocess_new_input(job_data_dict, vectorizer, encoder):
    """
    Preprocess a single new job posting for inference.

    Parameters:
    -----------
    job_data_dict : dict
        Dictionary with keys: title, location, department, description,
        requirements, company_profile, employment_type, required_experience, industry
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    encoder : OneHotEncoder
        Fitted categorical encoder

    Returns:
    --------
    scipy.sparse.csr_matrix
        Processed feature vector ready for model prediction
    """
    # Convert dict to DataFrame (single row)
    df = pd.DataFrame([job_data_dict])

    # Combine text fields
    df['combined_text'] = df.apply(combine_text_fields, axis=1)

    # Transform text
    X_text = vectorizer.transform(df['combined_text'])

    # Encode categoricals
    cat_cols = ['location', 'department', 'employment_type',
                'required_experience', 'industry']
    X_cat = df[cat_cols].fillna('Unknown')
    X_cat_encoded = encoder.transform(X_cat)

    # Combine
    X_combined = hstack([X_text, csr_matrix(X_cat_encoded)])

    return X_combined


if __name__ == "__main__":
    # Quick test with actual dataset
    print("\n" + "=" * 60)
    print("PREPROCESSING MODULE TEST")
    print("=" * 60)

    # Load raw data (add parent dir to path)
    import sys
    sys.path.insert(0, '..')
    from src.data_loader import load_data

    df = load_data('data/raw/fake_job_postings.csv')

    # Run pipeline
    X_train, X_test, y_train, y_test, vectorizer, encoder = create_preprocessing_pipeline(
        df, test_size=0.30, random_state=42, save_artifacts=True
    )

    print("\n✅ Preprocessing pipeline verified successfully!")
    print("\nOutput shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  y_train: {len(y_train)}")
    print(f"  y_test: {len(y_test)}")
