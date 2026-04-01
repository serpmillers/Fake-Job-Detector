#!/usr/bin/env python3
"""
Check if Day 1 setup is complete.
"""

import os

def check():
    print("🔍 Checking Day 1 Setup...\n")

    checks = {
        "Project folders": [
            ("data/raw", "dir"),
            ("data/processed", "dir"),
            ("notebooks", "dir"),
            ("src", "dir"),
            ("models", "dir"),
            ("figures", "dir"),
            ("reports", "dir")
        ],
        "Core files": [
            ("requirements.txt", "file"),
            (".gitignore", "file"),
            ("src/__init__.py", "file"),
            ("src/data_loader.py", "file"),
            ("notebooks/01_eda.ipynb", "file")
        ],
        "Dataset": [
            ("data/raw/fake_job_postings.csv", "file")
        ]
    }

    all_good = True

    for category, items in checks.items():
        print(f"{category}:")
        for path, kind in items:
            exists = os.path.exists(path) if kind == "file" else os.path.isdir(path)
            status = "✅" if exists else "❌"
            print(f"  {status} {path}")
            if not exists:
                all_good = False
        print()

    if all_good:
        print("🎉 Everything is ready!")
        print("\nNext steps:")
        print("  python run_eda.py")
    else:
        print("⚠️  Missing items found.")
        print("\nTo fix:")
        print("  1. Download dataset from Kaggle to data/raw/fake_job_postings.csv")
        print("  2. If folders missing, run: mkdir -p data/{raw,processed,external} notebooks src models figures reports")
        print("  3. If files missing, check job_alloc/SNEHIL_TASKS.md for content")

if __name__ == "__main__":
    check()
