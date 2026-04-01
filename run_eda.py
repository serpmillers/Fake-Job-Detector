#!/usr/bin/env python3
"""
Quick EDA runner.
This will generate the class imbalance plot and statistics.

Usage:
    python run_eda.py

Prerequisites:
    - Dataset downloaded to data/raw/fake_job_postings.csv
    - Install dependencies: pip install -r requirements.txt
"""

import sys
import os

# Add src to path
sys.path.insert(0, 'src')

try:
    from data_loader import load_data
except ImportError as e:
    print("❌ Error: Could not import data_loader.")
    print("Make sure you're running from the Job_dec directory")
    print(f"Details: {e}")
    sys.exit(1)

import matplotlib.pyplot as plt
import pandas as pd

def main():
    # Check if dataset exists
    data_path = 'data/raw/fake_job_postings.csv'
    if not os.path.exists(data_path):
        print(f"❌ Dataset not found at: {data_path}")
        print("\n📥 Please download the dataset:")
        print("   1. Go to: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction")
        print("   2. Download fake_job_postings.csv")
        print(f"   3. Place it at: {data_path}")
        print("\nThen run this script again.")
        return

    # Load data
    print("🔄 Loading dataset...")
    df = load_data(data_path)
    print()

    # Create output directories
    os.makedirs('figures', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    # Class distribution
    target_counts = df['fraudulent'].value_counts()
    print("📊 Creating class imbalance plot...")

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ['Genuine (0)', 'Fraud (1)']
    colors = ['#2ecc71', '#e74c3c']
    counts = [target_counts[0], target_counts[1]]

    bars = ax.bar(labels, counts, color=colors, edgecolor='black', linewidth=2)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'{count:,}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_title('Class Distribution: Severe Imbalance (Fraud ~5%)',
                 fontsize=16, pad=20, fontweight='bold')
    ax.set_ylabel('Number of Job Postings', fontsize=13)
    ax.set_xlabel('Class', fontsize=13)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/class_imbalance.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("✅ Saved: figures/class_imbalance.png")

    # Save statistics
    print("📝 Saving initial stats...")
    with open('reports/initial_stats.txt', 'w') as f:
        f.write("=== FAKE JOB POSTINGS - INITIAL STATISTICS ===\n\n")
        f.write(f"Dataset Shape: {df.shape}\n")
        f.write(f"\nColumns ({len(df.columns)} total):\n")
        for col in df.columns:
            f.write(f"  - {col}\n")
        f.write(f"\nTarget Distribution:\n")
        f.write(target_counts.to_string())
        f.write(f"\n\nFraud Percentage: {target_counts[1] / len(df) * 100:.2f}%")
        f.write(f"\nNon-Fraud Percentage: {target_counts[0] / len(df) * 100:.2f}%")

    print("✅ Saved: reports/initial_stats.txt")
    print("\n🎉 Day 1 complete! All deliverables ready.")
    print("\n📋 Deliverables:")
    print("   - figures/class_imbalance.png")
    print("   - reports/initial_stats.txt")
    print("\n📅 Next (Day 2): Implement text preprocessing in src/preprocessing.py")

if __name__ == "__main__":
    main()
