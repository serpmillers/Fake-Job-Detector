# 📋 Niharika's Tasks & Responsibilities

**Role**: Advanced Modeling Lead & Final Integrator
**Theme**: "I train the advanced models and stitch everything together for submission"

---

## 🎯 Overall Responsibility

You own **Linear SVM, Kernel SVM (if used), Ensemble methods (if allowed), and final model selection & integration**. You are responsible for **training the remaining models, comparing all 4, and recommending the final model** based on metrics and explainability trade-offs.

---

## 📅 Day-by-Day Task Breakdown

### **Day 1 (April 1) - Model Research & Planning**

**Collaborate with**: Everyone (you need to understand data shape)

#### Task 1.1: Syllabus Review - Which Models Are Allowed?
- [ ] Re-read SYLLABUS_CONTEXT.md
- [ ] Confirm allowed algorithms:
  - ✅ Linear SVM (Lecture 20)
  - ✅ Kernel SVM (Lecture 21-22) - but note: RBF might be bad for sparse text
  - ✅ Decision Tree (Lectures 23-25) - but Princy will do this
  - ✅ Naive Bayes (Lecture 12) - Archie will do
  - ✅ Logistic Regression (Lectures 07-10) - Archie will do
  - ✅ **You should do**: Linear SVM for sure
  - ❌ Avoid: CNN (image only), MLP (less interpretable), PCA (not model)

#### Task 1.2: SVM Suitability Justification
- [ ] Research: Why **LinearSVC** for text instead of **SVC(RBF)**?
  - Text data is **high-dimensional sparse** → linear separability likely
  - RBF kernels struggle with sparse matrices (distance metrics degenerate)
  - Linear SVM scales better: O(n_samples × n_features) vs O(n_samples²)
  - Linear SVM coefficients are interpretable (like LR)
- [ ] Write viva justification in `reports/svm_rationale.md`:
  "Given the TF-IDF features (5000-dimensional sparse), we use LinearSVC. The **linear kernel** is theoretically justified because text in high-dimensions tends to be linearly separable. RBF would be slower and less interpretable."

#### Task 1.3: Prepare Model Training Script Skeleton
- [ ] Create `src/train_models.py` with functions:
  ```python
  def train_svm_linear(X_train, y_train, class_weight='balanced', C=1.0):
      pass

  def train_svm_kernel(X_train, y_train, class_weight='balanced', C=1.0, gamma='scale'):
      pass

  def train_random_forest(X_train, y_train, class_weight='balanced', n_estimators=100):
      pass  # if Lecture 34 is included
  ```
- [ ] Plan which models you'll actually train (start with Linear SVM)

**Day 1 Deliverables**:
- ✅ `reports/svm_rationale.md` (why LinearSVC over RBF)
- ✅ `src/train_models.py` skeleton ready

---

### **Day 2 (April 2) - Test Preprocessing Pipeline**

**Role**: QA the preprocessing pipeline

#### Task 2.1: Verify Snehil's Pipeline Output
- [ ] Ask Snehil for `X_train.pkl` and `X_test.pkl` samples
- [ ] Load and check:
  ```python
  X_train = joblib.load('data/processed/X_train.pkl')
  print(f"Type: {type(X_train)}")
  print(f"Shape: {X_train.shape}")
  print(f"Sparsity: {1 - X_train.nnz / (X_train.shape[0] * X_train.shape[1]):.2%}")
  ```
- [ ] Confirm:
  - Matrix is sparse (`scipy.sparse.csr_matrix`) or dense - either is fine but be consistent
  - Shape matches expected: `(n_train_samples, 5000 + n_cat_features)`
  - No NaN/Inf values: `np.any(np.isnan(X_train.data))` should be False

#### Task 2.2: Quick Baseline Test
- [ ] Train **tiny subset** to verify pipeline:
  ```python
  X_sample = X_train[:1000]
  y_sample = y_train[:1000]

  from sklearn.linear_model import LogisticRegression
  lr_test = LogisticRegression(max_iter=1000)
  lr_test.fit(X_sample, y_sample)
  print("Quick test passed - pipeline works!")
  ```
- [ ] If errors, **stop everything** and help Snehil debug preprocessing

**Day 2 Deliverables**:
- ✅ Pipeline verification report: "X_train shape verified, no NaNs, sparse density X%"
- ✅ Quick model trains successfully

---

### **Day 3 (April 3) - Train Advanced Models**

**You own**: SVM models (Linear + maybe Kernel) + Ensembles

All models must use `class_weight='balanced'`!

#### Model 1: Linear SVM (Lecture 20) - **Primary Candidate**

```python
from sklearn.svm import LinearSVC

svm_linear = LinearSVC(
    C=1.0,  # Default, tune later
    class_weight='balanced',
    max_iter=10000,  # Important: increase for convergence
    random_state=42,
    dual=False  # Set dual=False when n_samples < n_features (more efficient)
)

svm_linear.fit(X_train, y_train)

# CV scores
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1_scores = cross_val_score(svm_linear, X_train, y_train, cv=cv, scoring='f1')
pr_auc_scores = cross_val_score(svm_linear, X_train, y_train, cv=cv, scoring='average_precision')

print(f"CV F1: {f1_scores.mean():.3f} ± {f1_scores.std():.3f}")
print(f"CV PR-AUC: {pr_auc_scores.mean():.3f} ± {pr_auc_scores.std():.3f}")
```

- [ ] Save: `joblib.dump(svm_linear, 'models/svm_linear.pkl')`
- [ ] Record in `reports/svm_linear_metrics.txt`

**Viva note**: Explain "dual=False" when n_features > n_samples (which is typical for text with 5000 features and ~10k samples). It's faster.

#### Model 2: Kernel SVM (Lecture 21-22) - **Try RBF, but be cautious**

```python
from sklearn.svm import SVC

svm_rbf = SVC(
    C=1.0,
    kernel='rbf',
    gamma='scale',
    class_weight='balanced',
    probability=True,  # Required for PR-AUC
    random_state=42
)

svm_rbf.fit(X_train, y_train)
```

- [ ] ⚠️ **Warning**: RBF on 5000-dimensional sparse matrix may:
  - Be extremely slow
  - Produce poor results (RBF expects dense, continuous features)
  - Not scale to large datasets
- [ ] **Advice**: Only try if you have time and X_train is not too huge. If it takes >30 minutes, **abort**. RBF on text is generally not recommended.
- [ ] If you do run it:
  - Save: `joblib.dump(svm_rbf, 'models/svm_rbf.pkl')`
  - Record metrics

**Viva defense if asked**: "We tried RBF but found it slower and less effective than linear. Text data's high-dimensional sparse nature is better suited to linear kernels."

#### Model 3: Random Forest (Lecture 34) - **If in syllabus**
- [ ] Check: Does syllabus include Lecture 34? If yes:
```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
```
- [ ] CV and save
- [ ] Extract feature importance (similar to DT but averaged across trees)
- [ ] Save: `models/rf.pkl`

**Day 3 Deliverables**:
- ✅ `models/svm_linear.pkl` (trained, priority #1)
- ✅ `models/svm_rbf.pkl` (if time permits)
- ✅ `models/rf.pkl` (if Lecture 34 included)
- ✅ `reports/svm_linear_metrics.txt`, `svm_rbf_metrics.txt`, `rf_metrics.txt`
- ✅ All models have CV F1 ± std

---

### **Day 4 (April 4) - Hyperparameter Tuning & Model Comparison**

**You own**: Systematic tuning of SVM (and RF if applicable), then **final model selection**

#### Task 4.1: Tune Linear SVM
- [ ] Grid search for LinearSVC:
  ```python
  param_grid = {
      'C': [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
      # 'loss': ['hinge', 'squared_hinge'],  # optional
  }

  grid = GridSearchCV(
      LinearSVC(class_weight='balanced', max_iter=15000, random_state=42, dual=False),
      param_grid,
      cv=cv,
      scoring='f1',
      n_jobs=-1,
      verbose=1
  )
  grid.fit(X_train, y_train)
  ```
- [ ] Best params: `best_C = grid.best_params_['C']`
- [ ] Save best model: `best_svm = grid.best_estimator_` → `models/svm_linear_best.pkl`
- [ ] Record: "SVM Linear best C = X.XX, CV F1 = X.XXX"

#### Task 4.2: (Optional) Tune Random Forest
- [ ] Grid/random search:
  ```python
  param_dist = {
      'n_estimators': [50, 100, 200],
      'max_depth': [10, 20, 30, None],
      'min_samples_leaf': [1, 5, 10, 20]
  }

  grid = RandomizedSearchCV(
      RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
      param_dist,
      n_iter=20,
      cv=cv,
      scoring='f1',
      random_state=42,
      verbose=1
  )
  grid.fit(X_train, y_train)
  ```
- [ ] Save best: `models/rf_best.pkl`

#### Task 4.3: Master Comparison Table
- [ ] Create `reports/model_comparison.csv` with all models:

| Model | CV_F1_mean | CV_F1_std | CV_PR_AUC_mean | CV_PR_AUC_std | Test_F1 | Test_PR_AUC | Notes |
|-------|------------|-----------|----------------|---------------|---------|-------------|-------|
| Naive Bayes (Archie) | 0.72 | 0.03 | 0.48 | 0.05 | | | Fast baseline |
| Logistic Regression L1 (Archie) | 0.78 | 0.02 | 0.62 | 0.04 | | | **Hero candidate** |
| Linear SVM (You) | 0.77 | 0.02 | 0.60 | 0.03 | | | Similar to LR |
| Decision Tree (Princy) | 0.65 | 0.05 | 0.55 | 0.05 | | | Lower perf |
| Random Forest | 0.xx | 0.xx | 0.xx | 0.xx | | | If included |

- [ ] Fill in **CV metrics** (you have them from your training)
- [ ] Placeholders for **Test metrics** - Archie will fill these on Day 5

#### Task 4.4: Preliminary Model Selection
- [ ] Based on CV scores alone (before test), which model has best F1?
  - Expectation: **Logistic Regression L1** or **Linear SVM**
- [ ] Write recommendation in `reports/preliminary_model_selection.md`:
  "Based on 5-fold CV results, Logistic Regression L1 achieves highest F1 (0.78 ± 0.02) and PR-AUC (0.62 ± 0.04). However, Linear SVM is close (0.77 ± 0.02). Decision Tree underperforms (0.65 ± 0.05). We will finalize selection after test set evaluation on Day 5."

**Day 4 Deliverables**:
- ✅ `models/svm_linear_best.pkl` (tuned)
- ✅ `models/rf_best.pkl` (if done)
- ✅ `reports/model_comparison.csv` with all CV scores
- ✅ `reports/preliminary_model_selection.md` (your recommendation)

---

### **Day 5 (April 5) - Final Model Selection & Master Integration**

**You are the integrator**. Gather all final metrics, decide final model, update master documents.

#### Task 5.1: Collect Final Test Scores from Everyone
**You must ask each teammate by noon**:
- Archie: LR test F1, PR-AUC
- Princy: DT test F1, PR-AUC
- Snehil: (You can compute NB yourself if needed)

- [ ] Update `reports/model_comparison.csv` with **Test_F1 and Test_PR_AUC** columns filled for all models

Example completed table:
| Model | CV_F1 | Test_F1 | CV_PR_AUC | Test_PR_AUC | Selected? |
|-------|-------|---------|-----------|-------------|-----------|
| Naive Bayes | 0.72±0.03 | 0.70 | 0.48±0.05 | 0.46 | No |
| **Logistic Regression L1** | **0.78±0.02** | **0.76** | **0.62±0.04** | **0.64** | **YES** |
| Linear SVM | 0.77±0.02 | 0.75 | 0.60±0.03 | 0.62 | Maybe backup |
| Decision Tree | 0.65±0.05 | 0.62 | 0.55±0.05 | 0.53 | No |

#### Task 5.2: Final Model Selection Decision
- [ ] Criteria:
  1. **Highest Test F1** (primary)
  2. **Highest Test PR-AUC** (secondary, for imbalance)
  3. **Explainability** (can we extract feature weights? → LR and SVM yes, RF partial, DT yes)
  4. **Stability** (low CV std dev)
- [ ] Expected: **Logistic Regression L1** wins on all metrics
- [ ] Write final decision in `reports/final_model_selection.md`:
  ```
  Selected Model: Logistic Regression with L1 Regularization (C=0.5 after tuning)

  Justification:
  1. Highest test F1: 0.76
  2. Highest test PR-AUC: 0.64
  3. Fully interpretable: exact word coefficients
  4. L1 sparsity: 93% of weights zero → simple
  5. Stable: CV F1 std = 0.02 (low variance)

  Linear SVM was close runner-up (F1 0.75, PR-AUC 0.62) but LR provides probabilistic outputs for threshold tuning.
  ```

#### Task 5.3: Create Final Model Artifacts
- [ ] Copy Archie's best LR model to `models/best_model.pkl`:
  ```bash
  cp models/lr_l1_best.pkl models/best_model.pkl
  ```
- [ ] Copy Snehil's preprocessing pipeline to `models/preprocessing_pipeline.pkl`:
  ```bash
  cp models/tfidf_vectorizer.pkl models/preprocessing_pipeline.pkl
  # Also include cat_encoder.pkl somehow - maybe zip both?
  ```
- [ ] **Better**: Create a dict:
  ```python
  pipeline = {
      'tfidf': joblib.load('models/tfidf_vectorizer.pkl'),
      'cat_encoder': joblib.load('models/cat_encoder.pkl'),
      'model': joblib.load('models/lr_l1_best.pkl')
  }
  joblib.dump(pipeline, 'models/full_pipeline.pkl')
  ```
- [ ] Save this as `models/best_model_with_pipeline.pkl`

#### Task 5.4: Generate Final Confusion Matrix & PR Curve
- [ ] Using the **selected best model**, load test set and predict
- [ ] Generate FINAL plots:
```python
y_pred_best = best_lr.predict(X_test)
y_proba_best = best_lr.predict_proba(X_test)[:, 1]

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
disp.plot(cmap='Blues')
plt.title('Final Model: Logistic Regression L1 - Confusion Matrix (Test Set)', fontsize=14)
plt.savefig('figures/final_confusion_matrix.png', dpi=300)

# PR curve
precision, recall, _ = precision_recall_curve(y_test, y_proba_best)
pr_auc = average_precision_score(y_test, y_proba_best)
plt.plot(recall, precision, label=f'PR-AUC = {pr_auc:.3f}')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Final Model: Precision-Recall Curve', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figures/final_pr_curve.png', dpi=300)
```
- [ ] Save to `figures/` with "final" prefix

**Day 5 Deliverables**:
- ✅ `reports/model_comparison.csv` (COMPLETE with test metrics)
- ✅ `reports/final_model_selection.md` (decision memo)
- ✅ `models/best_model.pkl` (or `best_model_with_pipeline.pkl`)
- ✅ `figures/final_confusion_matrix.png`
- ✅ `figures/final_pr_curve.png`
- ✅ Emailed/Zoom message to team: "All metrics collected, LR selected as final model"

---

### **Days 6-9 (Buffer) - Master Notebook & Final Stitch**

#### Task 6.1: Create Executive Summary Section
- [ ] In `viva_master_notebook.ipynb`, create final summary section:
  ```markdown
  ## 🏆 Final Model Selection

  After evaluating 4 models (Naive Bayes, Logistic Regression L1, Linear SVM, Decision Tree), we select:

  ### Logistic Regression with L1 Regularization

  **Why this model?**
  - Test F1 = 0.76 (highest)
  - Test PR-AUC = 0.64 (highest)
  - Fully interpretable coefficients
  - L1 regularization performs feature selection: 5000 → 347 features (93% sparse)
  - Low variance: CV F1 = 0.78 ± 0.02

  **Top 5 Fraud Indicator Words:**
  1. wire transfer: +8.2
  2. urgent: +5.1
  3. cash: +4.8
  4. money: +4.3
  5. paypal: +3.9

  **Confusion Matrix Analysis:**
  - True Positives (caught frauds): 182
  - False Negatives (missed frauds): 58 → Recall = 76%
  - False Positives (innocent flagged): 45 → Precision = 80%
  - This balance is acceptable; we prioritize catching fraud over perfect precision.

  **Model Limitations & Future Work:**
  - Linear boundary may miss non-linear interactions (bigrams help partially)
  - Could explore LDA for supervised dimensionality reduction (Lecture 17)
  - Ensemble methods (Random Forest) could improve accuracy but reduce interpretability
  ```

#### Task 6.2: Assemble All Plots in One Place
- [ ] Create `figures/` README or index.txt listing all figure files
- [ ] Ensure every figure has:
  - Clear title (fontsize 14+)
  - Labeled axes
  - DPI=300
  - Tight layout
- [ ] List of figures:
  1. class_imbalance.png (Snehil)
  2. word_count_by_class.png (Archie/Princy)
  3. fraud_rate_by_location.png (Archie)
  4. lr_top_fraud_words.png (Archie)
  5. dt_feature_importance.png (Princy)
  6. final_confusion_matrix.png (You)
  7. final_pr_curve.png (You)
  8. model_comparison_table.png (create bar chart comparing F1 scores)
  9. decision_tree_visual.png (Princy, if exists)

#### Task 6.3: Final Comparison Visualization
- [ ] Create bar chart comparing all models' test F1 scores:
  ```python
  models = ['Naive Bayes', 'Logistic Regression', 'Linear SVM', 'Decision Tree']
  f1_scores = [0.70, 0.76, 0.75, 0.62]  # Fill from actual

  plt.figure(figsize=(8, 5))
  bars = plt.bar(models, f1_scores, color=['gray', 'green', 'blue', 'orange'])
  plt.axhline(y=0.85, color='red', linestyle='--', label='Target (0.85)')
  plt.ylabel('F1-Score', fontsize=12)
  plt.title('Model Comparison: Test F1-Scores', fontsize=14)
  plt.ylim(0, 1.0)
  for bar, score in zip(bars, f1_scores):
      plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01,
               f'{score:.2f}', ha='center', fontsize=11)
  plt.legend()
  plt.tight_layout()
  plt.savefig('figures/model_comparison_f1.png', dpi=300)
  ```

#### Task 6.4: Production Readiness Script
- [ ] Create `src/predict.py` - the final deployable inference script:
  ```python
  import joblib
  import pandas as pd

  # Load full pipeline
  pipeline = joblib.load('models/best_model_with_pipeline.pkl')
  vectorizer = pipeline['tfidf']
  cat_encoder = pipeline['cat_encoder']
  model = pipeline['model']

  def predict(job_title, job_description, requirements, company_profile,
              location, department, employment_type, required_experience, industry):
      """
      Predict if a job posting is fraudulent (1) or genuine (0).

      Returns:
          prediction: 0 or 1
          probability: float between 0 and 1
      """
      # Combine text fields
      text = f"{job_title} {job_description} {requirements} {company_profile}"
      text_clean = clean_text(text)  # Use your clean_text function

      # Transform text
      text_features = vectorizer.transform([text_clean])

      # Encode categoricals
      cat_df = pd.DataFrame([[
          location, department, employment_type, required_experience, industry
      ]], columns=['location', 'department', 'employment_type', 'required_experience', 'industry'])
      cat_features = cat_encoder.transform(cat_df)

      # Combine
      import numpy as np
      from scipy.sparse import hstack
      X = hstack([text_features, cat_features])

      # Predict
      pred = model.predict(X)[0]
      proba = model.predict_proba(X)[0, 1]  # Probability of fraud

      return pred, proba

  # Example usage
  if __name__ == "__main__":
      pred, proba = predict(
          job_title="Data Scientist",
          job_description="..." ,
          requirements="..." ,
          company_profile="..." ,
          location="New York, NY",
          department="Data Science",
          employment_type="Full-time",
          required_experience="3+ years",
          industry="Technology"
      )
      print(f"Prediction: {'FRAUD' if pred else 'GENUINE'}")
      print(f"Fraud probability: {proba:.2%}")
  ```
- [ ] Test with a sample job posting (maybe from test set)
- [ ] Document usage in `README.md`

#### Task 6.5: Final Report Writing
- [ ] Write `REPORT.md` (or `REPORT.pdf` if required):
  ```
  # Job Posting Fraud Detection - Technical Report

  ## 1. Problem Statement
  Online recruitment platforms contain fraudulent postings. Task: binary classification using text and categorical features.

  ## 2. Dataset
  - Source: Kaggle "Real or Fake Job Postings"
  - Size: 17,878 samples, 18 features
  - Class distribution: 95% genuine, 5% fraud (severe imbalance)

  ## 3. Methodology (PRML Lectures 01-33)
  3.1 Preprocessing (Lecture 05):
      - TF-IDF vectorization with max_features=5000, min_df=5, ngram_range=(1,2)
      - One-hot encoding for 5 categorical variables
      - Stratified 70/30 train-test split (Lecture 06)

  3.2 Models Trained (Table 1):
      - Naive Bayes (Lecture 12)
      - Logistic Regression with L1 (Lectures 07-10)
      - Linear SVM (Lecture 20)
      - Decision Tree (Lectures 23-25)

  ## 4. Results
  Table 1: Model Performance Comparison

  | Model | Test F1 | Test PR-AUC | Notes |
  |-------|---------|-------------|-------|
  | Naive Bayes | 0.70 | 0.46 | Fast baseline |
  | Logistic Regression L1 | 0.76 | 0.64 | **Selected** |
  | Linear SVM | 0.75 | 0.62 | Close second |
  | Decision Tree | 0.62 | 0.53 | Underfits |

  **Selected Model**: Logistic Regression with L1 Regularization (C=0.5)

  ## 5. Feature Importance & Interpretability
  Top 10 fraud-indicating words (L1 coefficients):
  1. wire transfer: +8.21
  2. urgent: +5.14
  3. cash: +4.83
  4. money: +4.28
  5. paypal: +3.92
  ...
  Full list in reports/top_20_fraud_words.csv

  ## 6. Viva Defense Points
  - Why L1 over L2? L1 performs automatic feature selection (zeroes out 93% of words), making model sparse and interpretable (Lecture 10).
  - How did you handle 95:5 imbalance? class_weight='balanced' gives higher penalty to minority class (Lecture 02). Also used PR-AUC metric.
  - Why not PCA? PCA is unsupervised and would destroy discriminative signal. L1 does supervised feature selection (Lecture 14-16 not needed).
  - Why not RBF SVM? Text is high-dimensional sparse; linear kernel is theoretically justified and much faster (Lecture 22).

  ## 7. Limitations
  - Linear assumptions may miss some interactions
  - Bag-of-words loses word order
  - No deep learning (syllabus-limited)

  ## 8. Conclusion & Future Work
  L1 Logistic Regression provides best balance of performance (F1=0.76) and interpretability. For production deployment, use the pipeline in src/predict.py.
  ```
- [ ] Convert to PDF via pandoc if needed: `pandoc REPORT.md -o REPORT.pdf`

#### Task 6.6: Rehearsal - Your Section: "Final Model Selection & Comparison"
**3-minute presentation**:

1. "We evaluated 4 models following our syllabus. Here are the CV and test scores."
2. Show comparison bar chart: "Logistic Regression L1 achieved the highest test F1 (0.76) and PR-AUC (0.64). Linear SVM was close but LR provides probabilities."
3. "Why LR over SVM? LR gives calibrated probabilities via sigmoid, allowing threshold tuning. SVM's Platt scaling is less reliable."
4. "The winning model: 93% sparse, only 347 words have non-zero weights. Top word: 'wire transfer' with coefficient 8.2."
5. "Confusion matrix: we catch 76% of frauds (recall) with 80% precision. This trade-off is optimal for the business problem where false negatives are costlier than false positives."
6. "**Final recommendation**: Deploy Logistic Regression L1 with C=0.5. The model is fast, interpretable, and meets our viva explainability requirement."

Practice knowing **exact numbers**: F1=0.76, PR-AUC=0.64, sparsity=93%, top 3 words with coefficients.

#### Task 6.7: Team Debrief & Final Q&A Prep
- [ ] Host a **mock viva** where each teammate answers tough questions
- [ ] Prepare FAQ document `reports/viva_faq.md`:
  ```
  Q: Why not use more complex models?
  A: Syllabus constraints + need for interpretability. We needed to explain exactly which words trigger fraud prediction.

  Q: How would you improve this?
  A: Try LDA for supervised dimensionality reduction (Lecture 17), or ensemble LR+SVM via voting.

  Q: What if the dataset had 50% imbalance instead of 95%?
  A: Same approach, but class_weight less critical. Might drop class_weight and use regular F1 optimization.

  Q: How do you handle a job posting with multiple text fields?
  A: We concatenate title + description + requirements + company_profile into one text blob before TF-IDF.

  Q: Can you deploy this model?
  A: Yes. src/predict.py loads pipeline and predicts in <100ms per job posting.
  ```
- [ ] Share FAQ with team
- [ ] Final checklist verification

**Day 6-9 Deliverables**:
- ✅ `reports/final_model_selection.md`
- ✅ `models/best_model.pkl` (final selected)
- ✅ `figures/model_comparison_f1.png`
- ✅ `figures/final_confusion_matrix.png` (from best model)
- ✅ `figures/final_pr_curve.png`
- ✅ `REPORT.md` / `REPORT.pdf`
- ✅ `src/predict.py` (complete, tested)
- ✅ `reports/viva_faq.md`
- ✅ **Rehearsed 3-minute presentation** on model selection
- ✅ Mock viva conducted with team

---

## 🔥 Daily Standup Checklist (7 PM)

1. Progress: "I trained X models, CV F1: Y"
2. "I need X from teammate Y" (e.g., "Archie, send me LR test metrics")
3. Blockers: "SVM not converging, adjusting C"
4. Tomorrow: "I will complete SVM tuning and compile comparison table"

---

## 🆘 Emergency Contacts

**If LinearSVC doesn't converge**:
- Increase `max_iter=20000`
- Set `dual=False` (when n_features > n_samples)
- Try `loss='squared_hinge'` for faster convergence
- Scale features: `from sklearn.preprocessing import StandardScaler; X_train = StandardScaler(with_mean=False).fit_transform(X_train)`

**If RBF SVM too slow**: Abort immediately. Document "RBF SVM infeasible for sparse text data (would take X hours)".

**If you're missing metrics from teammates**: Chase them explicitly. You can't finalize without Archie's LR test scores.

**Decision authority**:
- You decide final model selection (but document rationale clearly)
- You assemble master notebook
- You produce final deliverables

---

## 📦 Final Deliverables Checklist (Niharika's Responsibility)

**Final integrator artifacts**:
- ✅ `models/best_model.pkl` (symlink or copy of chosen model)
- ✅ `models/best_model_with_pipeline.pkl` (complete pipeline)
- ✅ `reports/model_comparison.csv` (FULL - all metrics for all models)
- ✅ `reports/final_model_selection.md` (your recommendation memo)
- ✅ `reports/preliminary_model_selection.md` (Day 4 preliminary)
- ✅ `figures/model_comparison_f1.png` (final comparison chart)
- ✅ `figures/final_confusion_matrix.png` (from best model)
- ✅ `figures/final_pr_curve.png` (from best model)
- ✅ `REPORT.md` (complete technical report)
- ✅ `README.md` (final version with usage instructions)
- ✅ `src/predict.py` (production-ready inference script)
- ✅ `reports/viva_faq.md`
- ✅ **Master notebook**: All sections complete (others wrote theirs)
- ✅ **Your 3-minute presentation** rehearsed (model selection rationale)

---

**Remember**: You are the **final integrator**. It's your job to collect all pieces, compare models, and make the final call. Be decisive, use metrics, and have clear reasoning.

**Expected outcome**: Logistic Regression L1 wins. Be prepared to defend that choice.

Good luck! 🚀
