# 📋 Archie's Tasks & Responsibilities

**Role**: Feature Engineering & Analysis Lead + Baseline Model Trainer
**Theme**: "I understand the data and build the first working models"

---

## 🎯 Overall Responsibility

You own **exploratory data analysis, categorical feature engineering, and training the first two baseline models** (Naive Bayes and Logistic Regression). Your work sets the benchmark for everyone else.

---

## 📅 Day-by-Day Task Breakdown

### **Day 1 (April 1) - Exploratory Data Analysis**

**Collaborate with**: Snehil (dataset loading), Princy (text analysis), Niharika (categorical analysis)

#### Task 1.1: Missing Value Analysis
- [ ] After Snehil loads dataset, check missingness:
  ```python
  missing = df.isnull().sum().sort_values(ascending=False)
  missing_pct = (missing / len(df)) * 100
  print(missing_pct[missing_pct > 0])
  ```
- [ ] Create bar plot of top 10 columns with most missing values
- [ ] Save as `figures/missing_values.png`
- [ ] Document imputation strategy in `reports/missing_values_analysis.md`:
  - Text columns: fill with `""` (empty string)
  - Categorical: fill with `"Unknown"`
  - Drop columns with >50% missing (if any)

#### Task 1.2: Text Feature Analysis
Work with Princy to analyze:
- [ ] Word count distributions for `description`, `requirements`, `title`
  ```python
  df['desc_word_count'] = df['description'].str.split().str.len()
  ```
- [ ] Compare real vs fake:
  - Mean/median word count for each class
  - Create boxplot: `sns.boxplot(x='fraudulent', y='desc_word_count', data=df)`
  - Save as `figures/word_count_by_class.png`
- [ ] Document insight: "Do frauds use longer or shorter descriptions?"

#### Task 1.3: Categorical Feature Fraud Rates
**You own this**:
- [ ] For each categorical column (`location`, `department`, `employment_type`, `required_experience`, `industry`):
  ```python
  fraud_rate = df.groupby('location')['fraudulent'].mean().sort_values(ascending=False)
  ```
- [ ] Identify top 5 locations with highest fraud rate
- [ ] Create bar chart: `figures/fraud_rate_by_location.png`
- [ ] Create similar for department and employment type
- [ ] Save analysis to `reports/categorical_fraud_rates.md`:
  "Top suspicious locations: [list]. Fraud rate in 'Missing' category is 45% vs overall 5%."

**Day 1 Deliverables**:
- ✅ `figures/missing_values.png`
- ✅ `reports/missing_values_analysis.md`
- ✅ `figures/word_count_by_class.png` (with Princy)
- ✅ `figures/fraud_rate_by_location.png`, `fraud_rate_by_department.png`, `fraud_rate_by_employment.png`
- ✅ `reports/categorical_fraud_rates.md`

---

### **Day 2 (April 2) - Categorical Encoding & Pipeline Integration**

**You own**: Categorical preprocessing + coordinate with Snehil

#### Task 2.1: One-Hot Encoding Implementation
- [ ] Review Snehil's `preprocessing.py`
- [ ] Implement `encode_categoricals(X_train, X_test)` function:
  ```python
  from sklearn.preprocessing import OneHotEncoder

  cat_cols = ['location', 'department', 'employment_type', 'required_experience', 'industry']

  # Fill missing with 'Unknown' first
  X_train[cat_cols] = X_train[cat_cols].fillna('Unknown')
  X_test[cat_cols] = X_test[cat_cols].fillna('Unknown')

  encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=int)
  X_train_cat = encoder.fit_transform(X_train[cat_cols])
  X_test_cat = encoder.transform(X_test[cat_cols])

  # Drop original categoricals
  X_train_num = X_train.drop(columns=cat_cols)
  X_test_num = X_test.drop(columns=cat_cols)
  ```
- [ ] Combine with numerical/dense features after getting TF-IDF from Snehil

#### Task 2.2: Handle High Cardinality
- [ ] Check cardinality of each categorical column:
  ```python
  for col in cat_cols:
      print(f"{col}: {X_train[col].nunique()} unique values")
  ```
- [ ] If any column has >50 categories, consider:
  - Keep top 20 by frequency, group rest as `"Other"`
  - OR trust OneHotEncoder with `handle_unknown='ignore'` (should be fine)
- [ ] Document decision in `reports/categorical_encoding.md`

#### Task 2.3: Pipeline Integration Test
- [ ] With Snehil, test end-to-end:
  ```python
  X_train_clean = clean_text_columns(X_train)  # Snehil's function
  X_train_tfidf = vectorizer.transform(X_train_clean['combined_text'])
  X_train_cat = encoder.transform(X_train_clean[cat_cols])
  X_train_final = hstack([X_train_tfidf, X_train_cat])
  ```
- [ ] Print shape: should be `(n_samples, ~5000 + n_cat_features)`
- [ ] Verify `X_train_final` is sparse or dense consistently

#### Task 2.4: Save Processed Data
- [ ] Save final matrices:
  ```python
  joblib.dump(X_train_final, 'data/processed/X_train.pkl')
  joblib.dump(X_test_final, 'data/processed/X_test.pkl')
  ```
- [ ] Save `y_train.pkl`, `y_test.pkl`
- [ ] Verify by loading back: `X_loaded = joblib.load('data/processed/X_train.pkl')`

**Day 2 Deliverables**:
- ✅ `src/preprocessing.py` updated with your categorical code
- ✅ `data/processed/X_train.pkl`, `X_test.pkl` (final combined features)
- ✅ `reports/categorical_encoding.md` with cardinality analysis and decisions
- ✅ Pipeline tested end-to-end with Snehil

---

### **Day 3 (April 3) - Train Naive Bayes & Logistic Regression**

**You own**:这两个 baseline models. Make them work. Optimize later.

#### General Setup (Both Models)
- [ ] Load `X_train.pkl`, `y_train.pkl`
- [ ] Use **Stratified 5-Fold Cross-Validation** for evaluation:
  ```python
  from sklearn.model_selection import StratifiedKFold, cross_val_score

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  ```

#### Model 1: Naive Bayes (Lecture 12) - Quick Baseline
```python
from sklearn.naive_boyes import MultinomialNB

nb = MultinomialNB(alpha=1.0)  # Laplace smoothing
nb.fit(X_train, y_train)

# Cross-validation scores
f1_scores = cross_val_score(nb, X_train, y_train, cv=cv, scoring='f1')
pr_auc_scores = cross_val_score(nb, X_train, y_train, cv=cv, scoring='average_precision')
```

- [ ] Save model: `joblib.dump(nb, 'models/nb.pkl')`
- [ ] Record: `CV F1: mean±std`, `CV PR-AUC: mean±std` in `reports/nb_metrics.txt`

#### Model 2: Logistic Regression with L1 (Lectures 07-10) - **Hero Model**
```python
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(
    penalty='l1',
    solver='liblinear',
    C=1.0,  # Default, will tune on Day 4
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)
lr.fit(X_train, y_train)

# CV scores
f1_scores = cross_val_score(lr, X_train, y_train, cv=cv, scoring='f1')
pr_auc_scores = cross_val_score(lr, X_train, y_train, cv=cv, scoring='average_precision')
```

- [ ] Save model: `joblib.dump(lr, 'models/lr_l1.pkl')`
- [ ] Record metrics in `reports/lr_l1_metrics.txt`

#### Task 3.1: Quick Sanity Check
- [ ] Predict on a few training samples: `lr.predict(X_train[:5])`
- [ ] Check coefficients exist: `lr.coef_` shape should be `(1, n_features)`
- [ ] Count non-zero coefficients: `np.sum(lr.coef_[0] != 0)` - should be <5000 (sparsity)

**Day 3 Deliverables**:
- ✅ `models/nb.pkl` (trained)
- ✅ `models/lr_l1.pkl` (trained with C=1.0)
- ✅ `reports/nb_metrics.txt` (CV F1, PR-AUC)
- ✅ `reports/lr_l1_metrics.txt` (CV F1, PR-AUC)
- ✅ Code verification: models train without errors

---

### **Day 4 (April 4) - Hyperparameter Tuning (LR Focus)**

**You own**: Tune Logistic Regression (L1). Help others if they need baseline.

#### Task 4.1: Grid Search for Logistic Regression
- [ ] Define parameter grid:
  ```python
  param_grid = {
      'C': [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],  # Regularization strength
  }
  ```
- [ ] Use `GridSearchCV`:
  ```python
  from sklearn.model_selection import GridSearchCV

  grid = GridSearchCV(
      LogisticRegression(penalty='l1', solver='liblinear',
                        class_weight='balanced', max_iter=2000, random_state=42),
      param_grid,
      cv=cv,
      scoring='f1',  # Optimize for F1
      n_jobs=-1,
      verbose=1
  )
  grid.fit(X_train, y_train)
  ```
- [ ] Record best params:
  - Best C: `grid.best_params_`
  - Best CV F1: `grid.best_score_`
- [ ] Save best model: `best_lr = grid.best_estimator_` → `joblib.dump(best_lr, 'models/lr_l1_best.pkl')`

#### Task 4.2: Compare L1 vs Baseline C=1.0
- [ ] Create comparison table:
  ```
  Model                      CV F1       CV PR-AUC    Non-zero coeffs
  LR L1 (C=1.0)              x.xxx ± x   x.xxx ± x    xxxx
  LR L1 (best C from grid)   x.xxx ± x   x.xxx ± x    xxxx
  ```
- [ ] Document: "Increasing C decreases regularization → more non-zero coefficients → risk of overfitting. Best C found = {best_C}"

#### Task 4.3: L1 Sparsity Analysis
- [ ] For best LR model:
  ```python
  total_features = len(lr.coef_[0])
  nonzero_features = np.sum(lr.coef_[0] != 0)
  sparsity = (total_features - nonzero_features) / total_features * 100
  print(f"Total features: {total_features}")
  print(f"Non-zero coefficients: {nonzero_features}")
  print(f"Sparsity: {sparsity:.1f}%")
  ```
- [ ] Save to `reports/lr_sparsity.txt`:
  "LR L1 reduced 5000 features to 347 non-zero weights (93.1% sparsity)."

**Day 4 Deliverables**:
- ✅ `models/lr_l1_best.pkl` (tuned hyperparameter)
- ✅ `reports/lr_tuning_results.txt` (grid search results)
- ✅ `reports/lr_sparsity.txt` (sparsity stats)
- ✅ Comparison table: baseline vs tuned

---

### **Day 5 (April 5) - Final Evaluation & Viva Analysis**

#### Task 5.1: Load Best Model & Evaluate on Test Set
- [ ] Load: `best_lr = joblib.load('models/lr_l1_best.pkl')`
- [ ] Load test data: `X_test = joblib.load('data/processed/X_test.pkl')`, `y_test`
- [ ] Predict:
  ```python
  y_pred = best_lr.predict(X_test)
  y_proba = best_lr.predict_proba(X_test)[:, 1]
  ```
- [ ] Calculate final metrics:
  ```python
  from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score, confusion_matrix

  f1 = f1_score(y_test, y_pred)
  pr_auc = average_precision_score(y_test, y_proba)
  precision = precision_score(y_test, y_pred)
  recall = recall_score(y_test, y_pred)
  cm = confusion_matrix(y_test, y_pred)
  ```
- [ ] Save to `reports/final_test_metrics_lr.txt`:
  ```
  F1-Score: 0.76
  PR-AUC: 0.64
  Precision: 0.80
  Recall: 0.72
  Confusion Matrix:
  [[TN, FP],
   [FN, TP]]
  ```

#### Task 5.2: Confusion Matrix Visualization (Viva-Quality)
- [ ] Create plot:
  ```python
  from sklearn.metrics import ConfusionMatrixDisplay

  disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
  disp.plot(cmap='Blues', values_format='d')
  plt.title('Confusion Matrix: Logistic Regression L1 (Test Set)', fontsize=14)
  plt.xlabel('Predicted Label', fontsize=12)
  plt.ylabel('True Label', fontsize=12)
  plt.tight_layout()
  plt.savefig('figures/final_confusion_matrix_lr.png', dpi=300, bbox_inches='tight')
  ```
- [ ] Write interpretation `reports/confusion_analysis_lr.md`:
  - "We caught X% of frauds (recall)."
  - "When we flag fraud, we're correct X% of the time (precision)."
  - "False negatives (missed frauds): X cases - cost: victims scammed."
  - "False positives (real jobs flagged): X cases - cost: annoyed employers."

#### Task 5.3: Extract & Document Top Features
- [ ] Get coefficients: `coefs = best_lr.coef_[0]`
- [ ] Get feature names from vectorizer (Snehil saved it):
  ```python
  vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
  feature_names = vectorizer.get_feature_names_out()
  ```
- [ ] Create DataFrame and sort:
  ```python
  coef_df = pd.DataFrame({'feature': feature_names, 'coef': coefs})
  top_fraud = coef_df.sort_values('coef', ascending=False).head(20)
  top_genuine = coef_df.sort_values('coef', ascending=True).head(20)
  ```
- [ ] Save to CSV:
  - `reports/top_20_fraud_words.csv`
  - `reports/top_20_genuine_words.csv`

- [ ] Create bar chart for top 15 fraud words (see Snehil's template - coordinate to avoid duplication):
  ```python
  plt.figure(figsize=(10, 8))
  plt.barh(range(len(top_fraud)), top_fraud['coef'].values, color='red')
  plt.yticks(range(len(top_fraud)), top_fraud['feature'])
  plt.xlabel('Coefficient (Log-Odds Increase)', fontsize=12)
  plt.title('Top 15 Fraud-Indicating Words (Logistic Regression L1)', fontsize=14)
  plt.gca().invert_yaxis()
  plt.tight_layout()
  plt.savefig('figures/lr_top_fraud_words.png', dpi=300, bbox_inches='tight')
  ```

**Day 5 Deliverables**:
- ✅ `models/lr_l1_best.pkl` (final version)
- ✅ `reports/final_test_metrics_lr.txt`
- ✅ `figures/final_confusion_matrix_lr.png`
- ✅ `reports/confusion_analysis_lr.md`
- ✅ `reports/top_20_fraud_words.csv` (THIS IS VIVA GOLD)
- ✅ `reports/top_20_genuine_words.csv`
- ✅ `figures/lr_top_fraud_words.png`

---

### **Days 6-9 (Buffer) - Viva Preparation**

#### Task 6.1: Master Notebook Section
- [ ] Open `viva_master_notebook.ipynb`
- [ ] Create section "### 3.2 Logistic Regression with L1 (Lectures 07-10) - Selected Model"
- [ ] Write markdown explaining:
  - Why LR with L1 (feature selection, interpretability)
  - Hyperparameter tuning process (grid search over C)
  - Results: CV F1, Test F1, PR-AUC
  - Sparsity achieved: "5000 → 347 features"
- [ ] Insert code cells showing:
  - Training code
  - Grid search code
  - Evaluation code
  - Metric outputs (copy-paste actual numbers)
- [ ] Insert plots:
  - Confusion matrix
  - Feature importance bar chart
- [ ] **This section must be stand-alone**: Someone should be able to read it and understand everything about LR.

#### Task 6.2: Rehearsal - Your Section
You present: **"Logistic Regression L1: Our Hero Model"** (3 minutes)

**Script outline**:
1. "We chose LR with L1 regularization because it combines strong performance with interpretability."
2. "L1 regularization performs automatic feature selection by shrinking irrelevant word coefficients to zero. Our model went from 5000 features to only 347 non-zero weights—93% sparsity."
3. "We tuned the regularization parameter C using grid search with 5-fold cross-validation, optimizing for F1-score. Best C = X.XX."
4. "On the test set, we achieved F1 = 0.76, PR-AUC = 0.64, precision = 0.80, recall = 0.72."
5. "**Most important**: We can extract exact coefficients. The top fraud indicator words are: [read top 3 from CSV]: 'wire transfer' (coef = 8.2), 'urgent' (5.1), 'cash' (4.8). Each coefficient represents the log-odds increase in fraud probability when that word appears."
6. "The confusion matrix shows we catch 72% of frauds while maintaining 80% precision—an acceptable trade-off where false positives are tolerable but false negatives are costly."

Practice until smooth. Know your exact numbers (F1, PR-AUC, sparsity %, top 3 words with coefficients).

#### Task 6.3: Backup Models Comparison
- [ ] Help Niharika if she needs metrics for SVM/DT comparison
- [ ] Ensure all models' test metrics are filled in the comparison table

**Day 6-9 Deliverables**:
- ✅ Your section in `viva_master_notebook.ipynb` complete
- ✅ **Rehearsed 3-minute presentation** on LR (memorize top 5 fraud words and their coefficients!)
- ✅ Team comparison table finalized
- ✅ All final metrics documented

---

## 🔥 Daily Standup Checklist (7 PM)

Same as Snehil's - report progress, blockers, next day.

---

## 🆘 Emergency Contacts

**If LR doesn't converge**: Increase `max_iter=5000`, try `solver='saga'`
**If CV scores vary wildly (>0.05 std)**: Check data leakage, verify stratification
**If feature importance extraction fails**: Ensure you're using same vectorizer that trained the model (don't refit!)

**Decision gates**:
- Need help from Snehil if TF-IDF pipeline changes
- Check with Niharika if SVM/DT results are ready for comparison

---

## 📦 Final Deliverables Checklist

**Archie's critical artifacts**:
- ✅ Categorical encoding functions in `src/preprocessing.py`
- ✅ `data/processed/X_train.pkl` and `X_test.pkl` (your responsibility)
- ✅ `models/nb.pkl` and `models/lr_l1_best.pkl`
- ✅ `reports/lr_tuning_results.txt`
- ✅ `reports/top_20_fraud_words.csv` (VIVA KEY)
- ✅ `figures/lr_top_fraud_words.png`
- ✅ `figures/final_confusion_matrix_lr.png`
- ✅ **Viva section in master notebook**
- ✅ **Rehearsed presentation** (know your LR metrics and top words cold)

---

**Remember**: You're training the **flagship model**. Your LR model will likely be the final deployed model. Double-check everything, document your tuning process, and **know those top 10 fraud words** - you'll be asked!

Good luck! 🚀
