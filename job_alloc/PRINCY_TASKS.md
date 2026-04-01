# 📋 Princy's Tasks & Responsibilities

**Role**: Feature Engineering & Analysis Support
**Theme**: "I dig into the data to find patterns and build complementary features"

---

## 🎯 Overall Responsibility

You support Day 1-2 **exploratory analysis** and own Day 3 **Decision Tree training** plus Day 4 **feature selection experiments (PCA/LDA if needed)**. You are the **right-hand** to Archie for data understanding.

---

## 📅 Day-by-Day Task Breakdown

### **Day 1 (April 1) - Text Analysis Support**

**Collaborate with**: Archie (categorical), Snehil (setup), Niharika (model prep)

#### Task 1.1: Text Content Analysis
- [ ] After dataset loaded, analyze **text columns**: `title`, `description`, `requirements`, `company_profile`
- [ ] For each column, compute:
  - Missing percentage
  - Average word count
  - Character count
- [ ] Create comparison table `reports/text_characteristics.csv`:
  | Column | Missing % | Avg Words | Avg Chars | Used? |
  |--------|-----------|-----------|-----------|-------|
  | title | | | | Yes |
  | description | | | | Yes |
  | requirements | | | | Yes |
  | company_profile | | | | Maybe |

#### Task 1.2: Word Frequency Analysis
- [ ] Combine all text fields into one `combined_text` column temporarily for analysis
- [ ] Create vocabulary frequency plot:
  ```python
  from collections import Counter
  import itertools

  all_words = list(itertools.chain.from_iterable(df['combined_text'].str.lower().str.split()))
  word_freq = Counter(all_words)
  top_50 = word_freq.most_common(50)

  words, counts = zip(*top_50)
  plt.figure(figsize=(12, 6))
  plt.bar(range(50), counts)
  plt.xticks(range(50), words, rotation=90)
  plt.title('Top 50 Most Frequent Words in All Job Postings')
  plt.tight_layout()
  plt.savefig('figures/top_50_words.png', dpi=300)
  ```
- [ ] **Observation**: Will show common words like "job", "work", "team" that are probably not discriminative

#### Task 1.3: Fraud-Trigger Words Hunting
- [ ] Separate real vs fake datasets:
  ```python
  real_df = df[df['fraudulent'] == 0]
  fake_df = df[df['fraudulent'] == 1]
  ```
- [ ] Get word frequencies separately for each class
- [ ] Calculate **risk ratio** for words:
  ```
  P(word|fake) / P(word|real)
  ```
  High ratio = strongly associated with fraud
- [ ] Find top 20 fraud-associated words manually or with TF-IDF demo:
  ```python
  from sklearn.feature_extraction.text import TfidfVectorizer

  tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
  tfidf.fit(fake_df['combined_text'])  # Fit on fraud only
  feature_names = tfidf.get_feature_names_out()
  ```
  These are words most characteristic of fraud postings.
- [ ] Save findings to `reports/fraud_trigger_words_initial.md`:
  ```
  Initial hypothesis: Words like "wire", "transfer", "cash", "urgent", "money", "home", "easy" appear frequently in fraud posts.
  ```

**Day 1 Deliverables**:
- ✅ `reports/text_characteristics.csv`
- ✅ `figures/top_50_words.png`
- ✅ `reports/fraud_trigger_words_initial.md` with your top 20 suspicious words list

---

### **Day 2 (April 2) - Feature Selection Experiments**

**You own**: Testing PCA/LDA (Lectures 14-18) to see if dimensionality reduction helps

#### Task 2.1: Dimensionality Analysis
- [ ] After Snehil creates TF-IDF features, count dimensionality:
  ```python
  vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
  n_features = len(vectorizer.get_feature_names_out())
  print(f"TF-IDF feature dimension: {n_features}")
  ```
- [ ] Estimate if PCA would be useful: if n_features > 10000, reduction might help. But we limited to 5000 → likely not needed.
- [ ] Document in `reports/dimensionality_analysis.md`:
  "TF-IDF with max_features=5000 controls dimensionality directly. PCA would add computational overhead without clear benefit since L1 regularization already performs feature selection."

#### Task 2.2: PCA Experiment (Optional - Lecture 14-16)
- [ ] If you have time and n_features > 3000, test PCA for curiosity:
  ```python
  from sklearn.decomposition import PCA
  from sklearn.preprocessing import StandardScaler

  # Note: TF-IDF output is sparse; need to densify or use TruncatedSVD
  from sklearn.decomposition import TruncatedSVD  # Better for sparse

  svd = TruncatedSVD(n_components=500, random_state=42)
  X_train_pca = svd.fit_transform(X_train_tfidf)
  ```
- [ ] Explained variance:
  ```python
  explained = svd.explained_variance_ratio_.sum()
  print(f"SVD 500 components explains {explained:.2%} of variance")
  ```
- [ ] Document: "With 500 components we capture X% variance. However, PCA/SVD is unsupervised - it may discard discriminative information. L1 regularization is preferred as it's supervised."

#### Task 2.3: LDA Analysis (Lecture 17-18) - For Dimensionality Reduction?
- [ ] **LDA** can reduce dimensionality while maximizing class separation
- [ ] Test if data has enough samples per class for LDA:
  ```python
  n_classes = y_train.nunique()  # Should be 2
  max_components = min(n_classes - 1, X_train.shape[1])  # Max = 1 for binary
  print(f"LDA max components: {max_components}")  # Probably 1
  ```
- [ ] **Conclusion**: LDA for binary classification can only give 1 dimension → too reductive. Not suitable.
- [ ] Document in `reports/lda_analysis.md`:
  "LDA maximum components = min(n_classes-1, n_features) = 1 for binary. This collapses all features to a single discriminant axis, which loses too much information. **Not recommended** for this high-dimensional text problem."

#### Task 2.4: Decision on PCA/LDA
- [ ] **Recommendation**: Do NOT use PCA/LDA. Justify:
  1. TF-IDF with `max_features=5000` already controls dimensionality
  2. L1 regularization performs supervised feature selection
  3. PCA/LDA add steps that could harm interpretability (feature names lost)
  4. Curse of dimensionality mitigated by limiting vocabulary during vectorization (Lecture 04)
- [ ] Write final decision in `reports/dimensionality_reduction_decision.md`

**Day 2 Deliverables**:
- ✅ `reports/dimensionality_analysis.md`
- ✅ Optional: `reports/pca_experiment.md` (if you ran it)
- ✅ `reports/lda_analysis.md`
- ✅ `reports/dimensionality_reduction_decision.md` (final: **No PCA/LDA**)

---

### **Day 3 (April 3) - Decision Tree Training**

**You own**: Train and tune Decision Tree (Lecture 23-25)

#### Task 3.1: Decision Tree Baseline
- [ ] Load `X_train.pkl`, `y_train.pkl`
- [ ] Train basic tree:
  ```python
  from sklearn.tree import DecisionTreeClassifier

  dt = DecisionTreeClassifier(
      max_depth=None,  # Let it grow fully first to see overfitting
      min_samples_split=2,
      min_samples_leaf=1,
      class_weight='balanced',
      random_state=42
  )
  dt.fit(X_train, y_train)
  ```
- [ ] Cross-validation **immediately** to check variance:
  ```python
  f1_scores = cross_val_score(dt, X_train, y_train, cv=cv, scoring='f1')
  print(f"CV F1: {f1_scores.mean():.3f} ± {f1_scores.std():.3f}")
  ```
  - If std > 0.10, tree is **very unstable** (high variance)

#### Task 3.2: Tune to Prevent Overfitting
- [ ] Grid search over:
  ```python
  param_grid = {
      'max_depth': [5, 10, 15, 20, None],
      'min_samples_split': [2, 5, 10, 20, 50],
      'min_samples_leaf': [1, 5, 10, 20, 50]
  }
  ```
- [ ] Use `GridSearchCV` (or manual loop if grid too large):
  ```python
  from sklearn.model_selection import GridSearchCV

  grid = GridSearchCV(
      DecisionTreeClassifier(class_weight='balanced', random_state=42),
      param_grid,
      cv=cv,
      scoring='f1',
      n_jobs=-1,
      verbose=1
  )
  grid.fit(X_train, y_train)
  ```
- [ ] Get best estimator: `best_dt = grid.best_estimator_`
- [ ] Compare CV scores: baseline vs tuned
  ```
  Before tuning: 0.58 ± 0.12  (high variance!)
  After tuning:  0.65 ± 0.05  (more stable)
  ```

#### Task 3.3: Feature Importance Extraction
- [ ] Get importances: `importances = best_dt.feature_importances_`
- [ ] Get feature names from vectorizer (ask Snehil for vectorizer file)
- [ ] Create DataFrame and sort:
  ```python
  imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
  top_20 = imp_df.sort_values('importance', ascending=False).head(20)
  ```
- [ ] Save to `reports/dt_top_20_features.csv`
- [ ] Create bar chart:
  ```python
  plt.figure(figsize=(10, 6))
  plt.barh(range(len(top_20)), top_20['importance'].values)
  plt.yticks(range(len(top_20)), top_20['feature'])
  plt.xlabel('Gini Importance', fontsize=12)
  plt.title('Top 20 Features - Decision Tree', fontsize=14)
  plt.gca().invert_yaxis()
  plt.tight_layout()
  plt.savefig('figures/dt_feature_importance.png', dpi=300)
  ```
- [ ] **Observation**: Are fraud-adjacent words (`wire`, `transfer`, `urgent`) in the top 20? Should align with LR results!

#### Task 3.4: Tree Visualization (Viva Bonus)
- [ ] Export top 3 levels of the tree as text:
  ```python
  from sklearn.tree import export_text

  tree_rules = export_text(best_dt, feature_names=list(feature_names), max_depth=3)
  print(tree_rules)
  ```
- [ ] Save to `reports/decision_tree_rules.txt`:
  ```
  |--- feature_1234 <= 0.02
  |   |--- feature_567 <= 0.01
  |   |   |--- class: 0 (Real)
  |   |--- feature_567 >  0.01
  |   |   |--- class: 1 (Fake)
  ...
  ```
- [ ] Try to interpret: "First split on `wire_transfer` (feature_1234). If present, go to fraud branch."

**Day 3 Deliverables**:
- ✅ `models/dt.pkl` (tuned, best_dt)
- ✅ `reports/dt_metrics.txt` (CV F1 mean±std, best params)
- ✅ `reports/dt_top_20_features.csv`
- ✅ `figures/dt_feature_importance.png`
- ✅ `reports/decision_tree_rules.txt` (top 3 levels)
- ✅ Comparison note: "DT vs LR: Which has higher CV F1? LR likely better but DT more interpretable for viva."

---

### **Day 4 (April 4) - Feature Impact Analysis**

**You own**: Deep dive into **why certain features matter** across models

#### Task 4.1: Compare Feature Importance Across Models
- [ ] You have:
  - LR coefficients (from Archie's work)
  - DT feature importance (from your work)
- [ ] Create **overlap analysis**:
  - Top 20 LR fraud words (positive coefficients)
  - Top 20 DT important features
  - Find intersection: `set(lr_top_20) ∩ set(dt_top_20)`
- [ ] Document common indicators in `reports/common_fraud_features.md`:
  ```
  Words appearing in top 20 of BOTH LR and DT:
  - wire_transfer
  - urgent
  - cash
  - ...
  These are the most robust fraud indicators.
  ```
- [ ] Create Venn diagram (optional, if matplotlib-venn available) or just a list

#### Task 4.2: Error Analysis - Misclassified Examples
- [ ] Load best models (best_lr from Archie, best_dt from you)
- [ ] Load test set (`X_test.pkl`, `y_test`)
- [ ] Get predictions:
  ```python
  y_pred_lr = best_lr.predict(X_test)
  y_pred_dt = best_dt.predict(X_test)
  ```
- [ ] Find misclassified examples (for each model):
  ```python
  # False positives: predicted fraud but actually real
  fp_mask = (y_test == 0) & (y_pred_lr == 1)
  fp_examples = X_test[fp_mask]  # Need to inverse transform to original text

  # False negatives: predicted real but actually fraud
  fn_mask = (y_test == 1) & (y_pred_lr == 0)
  fn_examples = X_test[fn_mask]
  ```
- [ ] **Challenge**: X_test is TF-IDF matrix. Need to inverse transform to readable text:
  ```python
  # Get a few misclassified indices
  fp_indices = np.where(fp_mask)[0][:5]  # First 5 FPs

  # Inverse transform: get original text? Not directly possible with TF-IDF
  # Instead: load original df_test and examine those rows
  df_test_original = pd.read_csv('data/raw/fake_job_postings.csv').iloc[X_test.index]
  fp_originals = df_test_original[fp_mask]
  ```
- [ ] Examine text of FP examples: "Why were these flagged? What fraud-like words do they contain?"
- [ ] Examine FN examples: "What's missing from these fraud posts? Do they avoid suspicious keywords?"

- [ ] Write analysis `reports/error_analysis.md`:
  ```
  Common False Positive patterns:
  - High salary jobs with legitimate keywords but "urgent" triggers flag
  - Remote positions mentioning "work from home"

  Common False Negative patterns:
  - Sophisticated frauds avoiding obvious keywords like "wire"
  - Posts that copy-paste legitimate job descriptions
  ```

#### Task 4.3: Feature Ablation Study (Optional, Time-Permitting)
- [ ] Test impact of top features by ablating:
  ```python
  # Remove top 5 fraud words from test set
  top_5_words = top_fraud['feature'].head(5).tolist()
  X_test_ablated = X_test.copy()
  for word in top_5_words:
      idx = np.where(feature_names == word)[0][0]
      X_test_ablated[:, idx] = 0  # Zero out that feature

  # Re-evaluate best_lr on ablated set
  y_pred_ablated = best_lr.predict(X_test_ablated)
  f1_ablated = f1_score(y_test, y_pred_ablated)
  print(f"F1 after removing top 5 words: {f1_ablated:.3f} (was {original_f1:.3f})")
  ```
- [ ] If F1 drops significantly → confirms importance of those words
- [ ] Document in `reports/feature_ablation.md`

**Day 4 Deliverables**:
- ✅ `reports/common_fraud_features.md` (LR ∩ DT top features)
- ✅ `reports/error_analysis.md` with FP/FN examples and patterns
- ✅ Optional: `reports/feature_ablation.md` if you ran it
- ✅ Insights for viva: "We found that word X is strongest predictor; when we removed top 5 fraud words, F1 dropped from 0.76 to 0.62."

---

### **Day 5 (April 5) - Final Validation & Support**

#### Task 5.1: Decision Tree Final Evaluation
- [ ] Load `best_dt.pkl` (already tuned from Day 3)
- [ ] Load test set
- [ ] Predict and calculate metrics:
  ```python
  y_pred_dt = best_dt.predict(X_test)
  y_proba_dt = best_dt.predict_proba(X_test)[:, 1]

  f1_dt = f1_score(y_test, y_pred_dt)
  pr_auc_dt = average_precision_score(y_test, y_proba_dt)
  ```
- [ ] Save to `reports/dt_final_test_metrics.txt`
- [ ] Write comparison: "DT Test F1: 0.xx, PR-AUC: 0.xx vs LR: F1 0.76, PR-AUC 0.64 → LR better."

#### Task 5.2: Decision Tree Confusion Matrix
- [ ] Generate and save:
  ```python
  cm_dt = confusion_matrix(y_test, y_pred_dt)
  disp = ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=['Real', 'Fake'])
  disp.plot(cmap='Oranges')
  plt.title('Confusion Matrix: Decision Tree')
  plt.savefig('figures/confusion_matrix_dt.png', dpi=300)
  ```
- [ ] Append to `reports/confusion_comparison.md`:
  ```
  LR: TP=182, FN=58, FP=45, TN=4853
  DT: TP=165, FN=75, FP=52, TN=4846
  DT has more false negatives (missed frauds) → not as good.
  ```

#### Task 5.3: Tree Visualization for Viva (Bonus)
- [ ] Export tree with **max_depth=3** for readable visualization:
  ```python
  from sklearn.tree import plot_tree

  plt.figure(figsize=(16, 10))
  plot_tree(best_dt, max_depth=3, feature_names=feature_names,
            class_names=['Real', 'Fake'], filled=True, rounded=True,
            fontsize=8)
  plt.title('Decision Tree (Top 3 Levels) - For Viva Demonstration')
  plt.savefig('figures/decision_tree_visual.png', dpi=300, bbox_inches='tight')
  ```
- [ ] Identify one clear fraud path: "If `wire_transfer > 0.02 AND `urgent` > 0.01 → predict Fake"

**Day 5 Deliverables**:
- ✅ `reports/dt_final_test_metrics.txt`
- ✅ `figures/confusion_matrix_dt.png`
- ✅ `figures/decision_tree_visual.png` (if possible)
- ✅ `reports/confusion_comparison.md` (LR vs DT)
- ✅ Final recommendation: "DT is interpretable but LR outperforms on all metrics."

---

### **Days 6-9 (Buffer) - Viva Preparation**

#### Task 6.1: Master Notebook Section
- [ ] Create section in `viva_master_notebook.ipynb`:
  ```markdown
  ### 3.4 Decision Trees (Lectures 23-25)

  We trained a Decision Tree as an interpretable baseline that can provide explicit decision rules.

  #### Hyperparameter Tuning
  Grid searched over max_depth, min_samples_split, min_samples_leaf.
  Best parameters: max_depth=15, min_samples_leaf=30
  CV F1: 0.65 ± 0.05

  #### Results
  Test F1: 0.62, PR-AUC: 0.55

  #### Feature Importance
  Top features: [list from dt_top_20_features.csv]. Overlap with LR: X out of top 20 match.

  #### Interpretation
  Decision trees are less accurate but provide clear rules. See `decision_tree_rules.txt` for the first 3 splits.
  ```
- [ ] Insert:
  - Feature importance bar chart
  - Confusion matrix
  - Comparison table vs LR
  - Sample decision path for a misclassified example

#### Task 6.2: Rehearsal - Your Section
You present: **"Decision Trees & Feature Analysis"** (2-3 minutes)

**Script outline**:
1. "We trained a Decision Tree as an interpretable baseline. After tuning max_depth=15 and min_samples_leaf=30, we achieved CV F1 = 0.65."
2. "The top 5 most important features were: [read from `dt_top_20_features.csv`]. Notably, 4 of these overlap with LR's top features (wire_transfer, urgent, cash, money), confirming these are genuine fraud signals."
3. "We analyzed misclassifications. False negatives often lacked explicit fraud keywords - sophisticated scams. False positives tended to be legitimate jobs with 'urgent hire' or high salary phrases."
4. "Decision trees are visual but underperform compared to LR (F1 0.62 vs 0.76). However, they helped validate that the model is learning meaningful patterns, not memorizing."
5. "Our final recommendation: Use Logistic Regression L1 for production, but keep Decision Tree for explanation to non-technical stakeholders."

Practice until you can explain the DT-LR overlap finding clearly.

#### Task 6.3: Support Team
- [ ] Review everyone's sections for consistency
- [ ] Check that all metrics in master notebook match your `reports/*.txt` files
- [ ] Prepare to answer questions like: "Why did DT perform worse than LR?" (Answer: "LR with L1 is more stable in high-dimensional sparse spaces; DT tends to overfit on text bag-of-words.")

**Day 6-9 Deliverables**:
- ✅ Your section in `viva_master_notebook.ipynb`
- ✅ `reports/decision_tree_analysis_summary.md` (consolidated findings)
- ✅ **Rehearsed 3-minute presentation** on DT insights + feature analysis
- ✅ Cross-checked all numbers with Archie/Niharika

---

## 🔥 Daily Standup Checklist (7 PM)

1. Today's completed tasks
2. Blockers (e.g., "Can't get feature names from vectorizer - need Snehil's help")
3. Tomorrow's plan
4. Dependencies: "Archie, I need LR best model file to compare with DT"

---

## 🆘 Emergency Contacts

**If DT overfits terribly (CV F1 = 0.90, test F1 = 0.50)**: Increase `min_samples_leaf` to 100, reduce `max_depth` to 10
**If feature importance all zeros**: Check that you're using sparse matrix, maybe `min_samples_split` too high → decrease
**If memory error with grid search**: Use `RandomizedSearchCV` instead of full grid

**Collaboration needed**:
- **Snehil**: For vectorizer to get feature names
- **Archie**: To get LR coefficients for overlap analysis
- **Niharika**: To synchronize final model comparison table

---

## 📦 Final Deliverables Checklist

**Princy's critical artifacts**:
- ✅ `reports/text_characteristics.csv` (Day 1)
- ✅ `reports/fraud_trigger_words_initial.md` (Day 1)
- ✅ `reports/dimensionality_reduction_decision.md` (Day 2) - No PCA/LDA
- ✅ `models/dt.pkl` (tuned)
- ✅ `reports/dt_metrics.txt`
- ✅ `reports/dt_top_20_features.csv`
- ✅ `figures/dt_feature_importance.png`
- ✅ `reports/error_analysis.md`
- ✅ `figures/confusion_matrix_dt.png`
- ✅ `reports/common_fraud_features.md` (LR ∩ DT)
- ✅ **Viva section in master notebook** on DT + feature analysis
- ✅ **Rehearsed presentation** (know DT vs LR comparison, overlap findings)

---

**Remember**: You're the **feature detective**. Your analysis validates whether models are learning the same patterns. The LR-DT overlap finding is a **key viva talking point** - make sure you have that list ready.

Good luck! 🚀
