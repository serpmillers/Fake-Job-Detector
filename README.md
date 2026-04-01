# 🚀 Fake Job Posting Detection

**PRML/IML Course Project** - Using syllabus-constrained ML to detect fraudulent job postings.

## 📋 Quick Start

### 1. Setup Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Dataset
Download from Kaggle: https://www.kaggle.com/datasets/shivamb/real-or-fake-fakejobposting-prediction

Place `fake_job_postings.csv` in `data/raw/`

### 3. Run EDA (Day 1)
```bash
python run_eda.py
```
This generates:
- `figures/class_imbalance.png` - Viva-ready class distribution plot
- `reports/initial_stats.txt` - Dataset statistics

### 4. Start Day 2
After EDA is complete, next step: implement text preprocessing in `src/preprocessing.py`

See `job_alloc/SNEHIL_TASKS.md` for detailed day-by-day tasks.

---

## 📊 Project Structure

```
Job_dec/
├── data/
│   ├── raw/              # Place dataset here
│   ├── processed/        # Train/test splits after preprocessing
│   └── external/
├── notebooks/            # Jupyter notebooks
│   └── 01_eda.ipynb     # EDA notebook
├── src/                  # Source code
│   ├── data_loader.py   # Dataset loading
│   └── preprocessing.py # To be implemented Day 2
├── models/               # Trained models (.pkl files)
├── figures/              # Viva-quality plots
├── reports/              # Statistics and analysis
├── job_alloc/            # Individual task assignments
│   ├── SNEHIL_TASKS.md
│   ├── ARCHIE_TASKS.md
│   ├── PRINCY_TASKS.md
│   └── NIHARIKA_TASKS.md
├── SYLLABUS_CONTEXT.md   # Allowed algorithms (PRML Lectures 01-33)
├── IMPLEMENTATION_PLAN.md # Overall plan
└── run_eda.py           # Quick EDA runner

---

## 🎯 Team & Work Division

- **Snehil** - Data Engineer & Preprocessing (this README's focus)
- **Archie** - Feature Analyst & Logistic Regression
- **Princy** - Feature Detective & Decision Tree
- **Niharika** - Advanced Models & Final Integrator

See `job_alloc/TASK_MATRIX.md` for visual timeline.

---

## 📚 Methodology Scope

Only PRML/IML Lectures 01-33 algorithms:
- Naive Bayes, Logistic Regression (L1/L2), Linear SVM, Decision Tree
- TF-IDF, One-Hot Encoding
- Metrics: F1, PR-AUC, Confusion Matrix

See `SYLLABUS_CONTEXT.md` for complete list.

---

## 🗓️ Timeline (5-Day Sprint)

- **Day 1 (Apr 1)**: Setup + EDA
- **Day 2 (Apr 2)**: Preprocessing
- **Day 3 (Apr 3)**: Baseline Models (all train in parallel)
- **Day 4 (Apr 4)**: Hyperparameter Tuning
- **Day 5 (Apr 5)**: Final Evaluation
- **Days 6-9**: Buffer for documentation & viva prep

---

## ✅ Day 1 Checklist (Snehil)

- [ ] Project folders created
- [ ] `requirements.txt` ready
- [ ] Dataset downloaded to `data/raw/fake_job_postings.csv`
- [ ] `src/data_loader.py` works
- [ ] `run_eda.py` produces `figures/class_imbalance.png`
- [ ] `reports/initial_stats.txt` created

Run `python3 check_setup.py` to verify.

---

## 🔧 Troubleshooting

**Dataset not found**: Download from Kaggle link above
**Import errors**: Make sure virtual environment is activated
**Module not found errors**: Check you're in Job_dec directory (project root)

---

## 📞 Questions?

See your personal task file in `job_alloc/` for complete daily instructions.

"""

if __name__ == "__main__":
    print(__doc__)
