#!/usr/bin/env python3
"""
Verify that preprocessing artifacts are loaded correctly.
For teammates to confirm data is ready for Day 3 training.
"""

import joblib
import sys

def verify():
    print("🔍 Verifying preprocessing artifacts...\n")

    files_to_check = [
        ('data/processed/X_train.pkl', 'Training features'),
        ('data/processed/X_test.pkl', 'Test features'),
        ('data/processed/y_train.pkl', 'Training labels'),
        ('data/processed/y_test.pkl', 'Test labels'),
        ('models/tfidf_vectorizer.pkl', 'TF-IDF vectorizer'),
        ('models/cat_encoder.pkl', 'Categorical encoder'),
        ('models/feature_names.pkl', 'Feature names')
    ]

    all_good = True
    shapes = {}

    for path, desc in files_to_check:
        try:
            data = joblib.load(path)
            if 'X_train' in path:
                shapes['X_train'] = data.shape
            elif 'X_test' in path:
                shapes['X_test'] = data.shape
            elif 'y_train' in path:
                shapes['y_train'] = len(data)
            elif 'y_test' in path:
                shapes['y_test'] = len(data)
            print(f"✅ {desc}: {path}")
        except FileNotFoundError:
            print(f"❌ {desc}: {path} NOT FOUND")
            all_good = False
        except Exception as e:
            print(f"❌ {desc}: {path} ERROR - {e}")
            all_good = False

    if all_good:
        print("\n" + "="*60)
        print("✅ ALL ARTIFACTS LOADED SUCCESSFULLY")
        print("="*60)
        print(f"\nData ready for training:")
        print(f"  X_train: {shapes.get('X_train')}")
        print(f"  X_test:  {shapes.get('X_test')}")
        print(f"  y_train: {shapes.get('y_train')} samples")
        print(f"  y_test:  {shapes.get('y_test')} samples")
        print("\n🚀 Day 3: Ready to train models!")
        return 0
    else:
        print("\n❌ Missing or corrupted artifacts.")
        print("   Please run preprocessing pipeline first:")
        print("   python3 -c \"from src.preprocessing import *; ...\"")
        return 1

if __name__ == "__main__":
    sys.exit(verify())
