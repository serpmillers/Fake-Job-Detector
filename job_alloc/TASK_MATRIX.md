# 📋 Task Assignment Matrix

| Teammate | Primary Role | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Buffer Days 6-9 |
|----------|--------------|-------|-------|-------|-------|-------|----------------|
| **Snehil** | Data Engineer & Preprocessing Lead | Setup, Dataset download, Class imbalance plot | **Text cleaning + TF-IDF**, Categorical encoding support | Help debug pipeline | Feature coefficient extraction (from LR) | Final evaluation + model serialization | Documentation, predict.py, rehearsal (preprocessing section) |
| **Archie** | Feature Analyst & Baseline Model Trainer | Missing values, Text analysis, Categorical fraud rates | One-hot encoding, Pipeline integration | **Naive Bayes + Logistic Regression L1** (train both) | **LR L1 hyperparameter tuning** (grid search) | Test evaluation (LR final metrics), Confusion matrix, Feature importance plot | Notebook section (LR), Rehearsal (LR presentation) |
| **Princy** | Feature Detective & Decision Tree Trainer | Text word frequency, Fraud trigger words hunting | PCA/LDA analysis (decision: NO) | **Decision Tree** (train + tune) | Feature overlap analysis (LR ∩ DT), Error analysis | DT final evaluation, Tree visualization | Notebook section (DT + analysis), Rehearsal (feature analysis) |
| **Niharika** | Advanced Model Lead & Final Integrator | Model research, SVM rationale, Script skeleton | QA pipeline (verify Snehil's work) | **Linear SVM** (+ Kernel SVM/RF if time) | **SVM tuning**, Compile comparison table, Preliminary model selection | Collect all metrics, Final selection decision, Master integration | Master notebook assembly, Final report, predict.py, Rehearsal (model selection) |

---

## 🔗 Dependencies & Critical Path

```
Day 2: Snehil (TF-IDF) → Archie (encodes cats) → Combined pipeline complete
Day 3: All 4 train in parallel (no dependencies)
Day 4: Archie (LR tuning) → Princy (analyze LR coeffs) → Niharika (compare)
Day 5: Archie/Princy/Snehil provide test metrics → Niharika final selection
```

**Critical Path**: Snehil's preprocessing is **blocking** everyone. If Day 2 pipeline isn't ready, no one can train models on Day 3.

---

## 📦 Final Deliverables Ownership

| Artifact | Primary Owner | Also Contributed By |
|----------|---------------|---------------------|
| `data/processed/*.pkl` | Snehil | - |
| `models/tfidf_vectorizer.pkl` | Snehil | - |
| `models/nb.pkl` | Archie | - |
| `models/lr_l1_best.pkl` | Archie | - |
| `models/svm_linear_best.pkl` | Niharika | - |
| `models/dt.pkl` | Princy | - |
| `reports/top_20_fraud_words.csv` | Archie | Princy (overlap analysis) |
| `figures/class_imbalance.png` | Snehil | - |
| `figures/lr_top_fraud_words.png` | Archie | - |
| `figures/dt_feature_importance.png` | Princy | - |
| `figures/final_confusion_matrix.png` | Niharika | - |
| `reports/model_comparison.csv` | Niharika | All (provide metrics) |
| `viva_master_notebook.ipynb` | Niharika (integration) | All (their sections) |
| `REPORT.md` | Niharika | All (sections) |
| `src/predict.py` | Niharika | Snehil (pipeline logic) |
| `README.md` (final) | Niharika | Snehil (setup), Archie (best model info) |

---

## 🎯 Model Selection Responsibility

| Model | Trainer | Will it win? | Viva responsibility |
|-------|---------|--------------|---------------------|
| Naive Bayes | Archie | ❌ No | "Fast baseline" |
| **Logistic Regression L1** | **Archie** | ✅ **Probably YES** | **Know top 10 words + coefficients** |
| Linear SVM | Niharika | 🤔 Maybe 2nd | Explain why RBF not used |
| Decision Tree | Princy | ❌ No | Explain interpretability vs performance trade-off |

---

## ⚠️ Parallel Work Rules

1. **Day 3**: Everyone trains independently. Don't wait for others - start as soon as you have `X_train.pkl`
2. **Day 4**: Archie + Niharika should coordinate on SVM vs LR performance
3. **Day 5**: Everyone MUST provide metrics to Niharika by **12 PM NOON**
4. **Buffer Days**: Each person writes their notebook section independently, then Niharika merges

---

## 🚨 Red Flags (Tell team immediately if these happen)

- ❌ Snehil can't deliver `X_train.pkl` by end of Day 2 → **Reschedule Day 3**
- ❌ LR doesn't converge → Increase `max_iter` to 5000, switch solver to 'saga'
- ❌ SVM takes >30 minutes → Abort RBF, use LinearSVC only
- ❌ CV scores have huge variance (>0.10 std) → Check stratification, data leakage
- ❌ Niharika doesn't have all metrics by Day 5 noon → **Team fails** (everyone's responsibility)

---

## 💡 Success Definition

- ✅ All 4 models trained and evaluated with CV + Test metrics
- ✅ LR L1 coefficients extracted and top 20 words identified
- ✅ Confusion matrices and PR curves for best 2 models
- ✅ Master notebook complete with lecture references
- ✅ Can verbally explain: "Why LR? Top 5 fraud words? FP/FN trade-off?"
- ✅ Production-ready `predict.py` that works end-to-end

---

**Remember**: Parallel execution = finish faster. Start your Day 1 tasks **NOW**.
