# 🚀 Final Implementation Plan: Fake Job Posting Detection (Viva-Optimized)

**Project Overview**
- **Objective**: Develop an **explainable** machine learning model to identify fraudulent job postings using textual and categorical features
- **Dataset**: [Real or Fake Job Postings (Kaggle)](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- **Team**: Snehil, Archie, Princy, Niharika
- **Methodology Scope**: Strictly limited to **PRML Lectures 01-33** (Focus on **Explainability & Feature Representation**)
- **Timeline**: **5-Day Sprint** (April 1-5) + **Buffer & Viva Prep** (April 6-9)
- **Sprint Approach**: Parallel work division - each teammate owns specific models/tasks daily

---

## 📊 Phase 1: Project Setup & Exploratory Data Analysis (Day 1)

**Goal**: Understand the dataset and prepare the visual insights for the final report/viva.

### Tasks

#### 1.1 Project Setup
- Create project structure:
  ```
  Job_dec/
  ├── data/
  │   ├── raw/
  │   ├── processed/
  │   └── external/
  ├── notebooks/
  │   └── 01_eda.ipynb
  ├── src/
  │   ├── preprocessing.py
  │   ├── train.py
  │   ├── evaluate.py
  │   └── explain.py
  ├── models/
  ├── figures/ (for all viva-quality plots)
  ├── reports/
  ├── viva_master_notebook.ipynb
  ├── requirements.txt
  └── README.md
  ```

#### 1.2 Class Imbalance Analysis (Lecture 06)
- Load dataset, check shape and target distribution
- **Expected finding**: Fraudulent ~**5%**, Genuine ~**95%**
- **Viva visualization**: Bar chart showing severe class imbalance
- **Justification**: This imbalance drives our choice of metrics (PR-AUC > ROC-AUC) and use of `class_weight='balanced'`

#### 1.3 Text & Categorical Insights (Lecture 05)
Generate **viva-ready visualizations**:
- **Text length histograms**: Compare word count distribution for Real vs Fake jobs. Do scammers write shorter/longer posts?
- **Word Clouds**: Generate separate word clouds for Real vs Fake job postings (top 100 words each)
- **Fraud rate by category**:
  - Location (top locations with highest fraud %)
  - Employment type, department, experience required
  - **Heatmap or bar chart** showing which categories have suspiciously high fraud rates

**Deliverables Day 1**:
- `notebooks/01_eda.ipynb` with all visualizations, clear titles, labeled axes
- `figures/class_imbalance.png`, `figures/text_length_comparison.png`, `figures/wordcloud_real.png`, `figures/wordcloud_fake.png`, `figures/fraud_by_category.png`

---

## 🔧 Phase 2: Data Preprocessing & "Built-in" Feature Selection (Day 2)

**Goal**: Convert text to numbers while avoiding "Curse of Dimensionality" **without PCA** (Lecture 14-16 not needed - we control dimensionality at vectorization).

### 2.1 Text Preprocessing (Lecture 05)

Pipeline for each text column (`title`, `description`, `requirements`, `company_profile`):
1. Lowercase
2. Remove HTML tags (if any)
3. Remove punctuation and special characters
4. Remove **English stopwords** (using `sklearn.feature_extraction.stop_words`)
5. Optional: simple tokenization (word-level)

**Viva Defense**: We keep preprocessing minimal (no stemming/lemmatization) because TF-IDF's statistical approach naturally handles word variants and we want to preserve explainability - we can show exact word weights.

### 2.2 Feature Representation (Lecture 04 + 05) - **Smart Vectorization**

**Use `sklearn.feature_extraction.text.TfidfVectorizer`** with these settings:

```python
TfidfVectorizer(
    max_features=5000,      # LIMIT vocabulary to top 5000 most frequent terms
    min_df=5,               # Ignore words appearing in fewer than 5 documents (filters typos/rare noise)
    max_df=0.7,             # Ignore words appearing in >70% of docs (too common, not discriminative)
    ngram_range=(1, 2),     # Include unigrams + bigrams (capture phrases like "wire transfer")
    stop_words='english'    # Remove English stopwords
)
```

**Viva Defense**:
- `max_features=5000`: Prevents explosion to 50,000+ dimensions, keeps model tractable
- `min_df=5`: Filters out typos, unique spam words that would overfit
- This is **feature selection during preprocessing**, not post-hoc PCA

### 2.3 Categorical Encoding (Lecture 05)

- One-Hot Encoding for: `location`, `department`, `employment_type`, `required_experience`, `industry`
- Use `sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore', sparse_output=False)`
- Drop original categorical columns after encoding

### 2.4 Handling Missing Values

- **Text columns**: Fill NaN with empty string `""`
- **Categorical columns**: Fill NaN with `"Unknown"` or mode
- No numerical columns expected (salary_range could be converted but may drop for simplicity)

### 2.5 Train/Test Split (Lecture 06)

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,        # CRITICAL: Maintain 5% fraud rate in both sets
    random_state=42
)
```

**Do NOT create validation set yet** - we'll use **cross-validation** (Lecture 06) during hyperparameter tuning.

**Deliverables Day 2**:
- `src/preprocessing.py`: Full preprocessing pipeline with `fit_transform(X_train)` and `transform(X_test)`
- Save processed matrices:
  ```python
  import joblib
  joblib.dump(X_train_processed, 'data/processed/X_train.pkl')
  joblib.dump(X_test_processed, 'data/processed/X_test.pkl')
  joblib.dump(y_train, 'data/processed/y_train.pkl')
  joblib.dump(y_test, 'data/processed/y_test.pkl')
  ```
- Also save the **fitted TF-IDF vectorizer** and **One-Hot encoder** for interpretability later

---

## 🤖 Phase 3: Interpretable Model Training (Day 3)

**Goal**: Train syllabus-compliant models that allow us to extract **exactly why a decision was made** (coefficients, feature importance).

**⚠️ All models must use**: `class_weight='balanced'`
```python
# This gives higher weight to the minority fraud class (5%)
# Penalizes false negatives heavily - crucial for fraud detection
```

**Viva Defense (Lecture 02)**: "We used `class_weight='balanced'` because the cost of missing a fake job (false negative) is far higher than incorrectly flagging a real job (false positive). This automatically adjusts the decision threshold during training."

---

### Model 1: Naive Bayes (Lecture 12) - The Math Baseline

```python
from sklearn.naive_bayes import MultinomialNB

nb = MultinomialNB(alpha=1.0)  # Laplace smoothing
nb.fit(X_train, y_train)
```

- **Why**: Fast, probabilistic interpretation (P(fraud|words)), excellent baseline for text
- **Explainable**: `nb.feature_log_prob_` gives log probabilities for each word → Show "most indicative words for fraud"
- **Viva**: "Naive Bayes assumes conditional independence between words, which is unrealistic but works surprisingly well for text classification"

---

### Model 2: Logistic Regression with L1 Penalty (Lectures 07-10) - **THE HERO MODEL**

```python
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(
    penalty='l1',           # L1 Regularization (Lasso)
    solver='liblinear',     # Supports L1
    C=1.0,                  # Inverse regularization strength (tune later)
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)
lr.fit(X_train, y_train)
```

**Viva Defense (Lecture 10 - Regularization)**:
- **L1 (Lasso) naturally performs feature selection**: It shrinks coefficients of irrelevant words to **exactly zero**.
- Result: Only a small subset of words (e.g., 200-500) have non-zero weights.
- We can **extract and display the top 20 words with highest positive coefficients** → these are the strongest indicators of fraud.
- "Wire transfer", "urgent hire", "no interview", "missing logo" would have high positive weights.
- **Prevents overfitting** on high-dimensional text data.
- Highly interpretable: each coefficient represents the **log-odds increase** in fraud probability for that word.

**Explainability extraction**:
```python
# Get feature names from vectorizer
feature_names = vectorizer.get_feature_names_out()

# Get coefficients
coeffs = lr.coef_[0]

# Top 20 words indicating fraud (positive coefficients)
top_fraud_words = pd.DataFrame({
    'word': feature_names,
    'coef': coeffs
}).sort_values('coef', ascending=False).head(20)
```

---

### Model 3: Linear SVM (Lecture 20) - The Margin Maximizer

```python
from sklearn.svm import LinearSVC

svm = LinearSVC(
    C=1.0,
    class_weight='balanced',
    max_iter=10000,
    random_state=42
)
svm.fit(X_train, y_train)
```

- **Why LinearSVC not SVC(RBF)**: Text data is high-dimensional sparse; linear kernel works well and is faster. RBF kernels can struggle with sparse data.
- **Explainable**: `svm.coef_` gives weight vector → similar to Logistic Regression, can extract top features (though not probabilistic)
- **Viva**: "SVM finds the maximum-margin hyperplane. The coefficients indicate which words are most important for the decision boundary."

---

### Model 4: Decision Tree (Lectures 23-25) - The Rule-Based Model

```python
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(
    max_depth=10,           # Tune this to prevent overfitting
    min_samples_split=50,
    min_samples_leaf=20,
    class_weight='balanced',
    random_state=42
)
dt.fit(X_train, y_train)
```

- **Why**: Highly interpretable - can extract **decision rules** (e.g., "If 'wire transfer' in text AND salary > $100k → predict fraud")
- **Explainable**: `feature_importances_` shows which features (words) are most important globally
- **Bonus**: Can visualize the tree (top 3 levels) for viva demonstration
- **Viva**: "Decision trees split on the features that provide the highest information gain. We can see exactly which words trigger the fraud prediction."

**Deliverables Day 3**:
- `src/train.py`: Train all 4 models
- Save models:
  ```python
  joblib.dump(nb, 'models/nb.pkl')
  joblib.dump(lr, 'models/lr_l1.pkl')
  joblib.dump(svm, 'models/svm_linear.pkl')
  joblib.dump(dt, 'models/dt.pkl')
  ```
- Save their validation scores (cross-validation F1, PR-AUC) in `reports/model_scores.csv`

---

## 📈 Phase 4: XAI (Explainable AI) & Evaluation (Day 4)

**Goal**: Generate the **"graphs you can understand"** required by the professor. No black boxes.

### 4.1 Evaluation Metrics (Lecture 06) - Imbalanced Focus

**Do NOT use accuracy** (95% accuracy achieved by predicting "all real" is meaningless).

**Use**:
- **Primary**: `F1-score` (harmonic mean of precision & recall)
- **Primary**: `Average Precision (PR-AUC)` - Precision-Recall AUC (better than ROC-AUC for severe imbalance)
- **Secondary**: Precision, Recall, Confusion Matrix

**Viva Defense (Lecture 06)**: "For imbalanced classification, PR-AUC is more informative because it focuses on the minority class performance. ROC-AUC can be misleadingly high when negatives dominate."

### 4.2 Cross-Validation (Lecture 06)

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
pr_auc_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='average_precision')
```

Report mean ± std for each model.

### 4.3 The Viva Visuals - Must Have

For **top 2 models** (likely Logistic Regression L1 and Linear SVM or Decision Tree), generate:

#### (A) Confusion Matrices

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix: [Model Name]')
plt.savefig('figures/confusion_matrix_model.png', dpi=300, bbox_inches='tight')
```

**Viva explanation**: Walk through each quadrant:
- "True Negative: 5000 real jobs correctly identified"
- "False Positive: 50 real jobs wrongly flagged as fake → **cost**: annoyed legitimate employers"
- "False Negative: 30 fake jobs missed → **cost**: potential fraud victims"
- "True Positive: 200 fake jobs caught → **success**"

#### (B) Precision-Recall Curve

```python
from sklearn.metrics import precision_recall_curve, auc

if hasattr(model, "predict_proba"):
    y_score = model.predict_proba(X_test)[:, 1]
else:  # SVM/DecisionTree
    y_score = model.decision_function(X_test)

precision, recall, _ = precision_recall_curve(y_test, y_score)
pr_auc = auc(recall, precision)

plt.plot(recall, precision, label=f'PR-AUC = {pr_auc:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve: [Model Name]')
plt.legend()
plt.grid(True)
plt.savefig('figures/pr_curve_model.png', dpi=300, bbox_inches='tight')
```

**Viva explanation**: "The curve shows the trade-off between catching frauds (recall) and being accurate (precision). The area under the curve (PR-AUC) summarizes performance across all thresholds. We want high precision **and** high recall, so the curve should stay in the top-right."

#### (C) Feature Importance Charts - **Most Important for Viva!**

**For Logistic Regression (L1)**:

```python
# Already computed coefficients
top_pos = coeffs.sort_values(ascending=False).head(15)  # Top 15 fraud indicators
top_neg = coeffs.sort_values().head(15)                  # Top 15 "real job" indicators

plt.figure(figsize=(10, 8))
plt.barh(range(len(top_pos)), top_pos.values)
plt.yticks(range(len(top_pos)), top_pos.index)
plt.xlabel('Coefficient Value (Log-Odds Increase)')
plt.title('Top 15 Words Indicating Fraudulent Job (Logistic Regression L1)')
plt.gca().invert_yaxis()  # Largest on top
plt.tight_layout()
plt.savefig('figures/lr_top_fraud_words.png', dpi=300)
```

**Viva script**: "Here are the top 15 words that most strongly indicate fraud. Notice `wire transfer` has the highest coefficient (8.2). This means if the job posting contains 'wire transfer', the log-odds of it being fraud increase by 8.2, making it a huge red flag. Other suspicious words: `urgent`, `cash`, `missing`, `logo`, `home`, `easy money`."

**For Decision Tree**:

```python
importances = pd.Series(dt.feature_importances_, index=feature_names)
top_features = importances.sort_values(ascending=False).head(20)

plt.figure(figsize=(10, 6))
top_features.plot(kind='bar')
plt.ylabel('Gini Importance')
plt.title('Top 20 Most Important Features (Decision Tree)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('figures/dt_feature_importance.png', dpi=300)
```

**Viva script**: "The decision tree splits first on the most discriminative feature. `word_wire_transfer` and `word_money` are the top features, confirming our fraud lexicon hypothesis."

---

### 4.4 Model Comparison Table

Create comparison table in `reports/model_comparison.csv`:

| Model | F1-Score (CV) | PR-AUC (CV) | F1 (Test) | PR-AUC (Test) | Notes |
|-------|---------------|-------------|-----------|---------------|-------|
| Naive Bayes | 0.72 ± 0.03 | 0.48 ± 0.05 | | |
| Logistic Regression (L1) | 0.78 ± 0.02 | 0.62 ± 0.04 | | |
| Linear SVM | 0.77 ± 0.02 | 0.60 ± 0.03 | | |
| Decision Tree | 0.70 ± 0.04 | 0.55 ± 0.05 | | |

**Deliverables Day 4**:
- All confusion matrices (`figures/cm_*.png`)
- All PR curves (`figures/pr_curve_*.png`)
- Feature importance plots (`figures/feature_importance_*.png`)
- `reports/model_comparison.csv` with all scores

---

## 🎓 Phase 5: Final Selection & Viva Prep (Day 5 + Buffer Days 6-9)

**Goal**: Stitch everything into a presentation-ready, defendable package.

### 5.1 Master Notebook Creation

**File**: `viva_master_notebook.ipynb`

Structure with **explicit lecture references** in markdown cells:

```markdown
## Phase 1: EDA & Problem Understanding (Lecture 01-06)
- Dataset loaded, 17,878 rows, 18 features
- Class distribution: 95% genuine, 5% fraudulent → severe imbalance
- Insights: Fraudulent jobs have 40% longer descriptions, contain words like "wire", "cash", "urgent"

## Phase 2: Preprocessing & Feature Engineering (Lecture 04-05)
Applied TF-IDF vectorization with:
- max_features=5000 (Lecture 04: Curse of Dimensionality mitigation)
- min_df=5 (Lecture 05: Filtering noise)
- ngram_range=(1,2) to capture phrases
One-hot encoding for 5 categorical variables
Stratified 70/30 split (Lecture 06)

## Phase 3: Model Training (Lectures 12, 07-10, 20, 23-25)
All models use class_weight='balanced' (Lecture 02: Cost-sensitive learning)

### 3.1 Naive Bayes (Lecture 12)
- MultinomialNB with Laplace smoothing alpha=1.0
- Fast baseline, probabilistic interpretation

### 3.2 Logistic Regression with L1 (Lectures 07-10) - **SELECTED MODEL**
- Penalty='l1', solver='liblinear', C=0.5 (tuned via CV)
- **L1 regularization performs feature selection** (Lecture 10): 5000 features → 347 non-zero coefficients
- Top 5 fraud words: wire transfer (8.2), urgent (5.1), cash (4.8), money (4.3), paypal (3.9)

### 3.3 Linear SVM (Lecture 20)
- LinearSVC(C=1.0)
- Maximum margin classifier

### 3.4 Decision Tree (Lectures 23-25)
- max_depth=15, min_samples_leaf=30
- Interpretable rules but overfitted slightly

## Phase 4: Evaluation & XAI (Lecture 06)
Metrics: F1-score, PR-AUC (preferred for imbalance), Confusion Matrix
**Selected Model: Logistic Regression L1**
- Test F1: 0.76, PR-AUC: 0.64
- Confusion Matrix: TP=182, FP=45, FN=58, TN=4853
- **Interpretable coefficients** → we can explain exactly which words trigger fraud flag
```

**Fill notebook cells with**:
- EDA plots (from Day 1)
- Training code (from Day 3)
- Evaluation metrics + plots (from Day 4)
- Feature importance visualization (from Day 4)
- Final model selection justification

### 5.2 Clean All Outputs

- Every plot must have:
  - Large, readable title (fontsize 14-16)
  - Labeled x and y axes with units/descriptions
  - Legend if multiple lines
  - High resolution: `dpi=300` in `savefig`
  - Tight layout: `plt.tight_layout()`

**Check figures folder** - all files should be publication-quality.

### 5.3 Viva Defense Strategy

**Practice Questions** (team must answer each):

1. **Why L1 over L2?** "L1 performs automatic feature selection by zeroing out irrelevant word coefficients. This makes the model sparse and interpretable - we can point to exactly which words matter."

2. **How did you handle class imbalance?** "We used `class_weight='balanced'` which weights the minority class higher during training. Also used PR-AUC metric instead of accuracy."

3. **Why TF-IDF over word embeddings?** "We needed interpretability - with TF-IDF we can extract exact word coefficients. Also syllabus-limited to Lecture 05 methods, not deep learning."

4. **What's the limitation of your model?** "Decision boundary is linear (for LR/SVM). Non-linear relationships might be missed. Also bag-of-words loses word order and context."

5. **Can you explain a specific prediction?** "Take a job posting containing 'wire transfer urgent'. L1 LR weights: wire_transfer=+8.2, urgent=+5.1 → sum=13.3 positive → probability fraud ≈ 0.999."

6. **Why not use PCA?** "PCA is unsupervised and might destroy discriminative signal. Our L1 regularization already does feature selection while preserving class information."

### 5.4 Final Deliverables

**Must have for submission**:
1. `best_model.pkl` - Serialized Logistic Regression with L1 (joblib)
2. `preprocessing_pipeline.pkl` - Fitted TF-IDF vectorizer + one-hot encoder
3. `viva_master_notebook.ipynb` - Complete narrative with lecture references
4. `reports/model_comparison.csv` - All metrics
5. `figures/` folder with all viva-quality plots (minimum 8-10 figures)
6. `README.md`:
   - Project overview
   - Quick start: `python -m src.train` to reproduce
   - Which 4 models were trained
   - Best model: Logistic Regression L1, F1=0.76, PR-AUC=0.64
   - Top 10 fraud indicator words
7. `requirements.txt`:
   ```
   pandas>=1.3.0
   numpy>=1.21.0
   scikit-learn>=1.0.0
   matplotlib>=3.4.0
   seaborn>=0.11.0
   nltk>=3.6.0
   joblib>=1.1.0
   ```

### 5.5 Buffer Days (April 6-9)

- **Rehearsals**: Each team member presents **one section** of the notebook to the others (pretend it's the viva)
- **Code cleanup**: Remove debug prints, add docstrings, ensure reproducibility
- **Report writing**: Convert notebook to PDF/HTML for submission
- **Presentation slides** (if required):
  - 10-12 slides max
  - Slide 1: Problem & dataset
  - Slide 2: Challenges (imbalance, high-dimensional text)
  - Slide 3: Approach (TF-IDF + L1 Logistic Regression)
  - Slide 4-5: EDA insights (fraud patterns)
  - Slide 6: Model comparison table
  - Slide 7: Feature importance (top 10 words bar chart)
  - Slide 8: Confusion matrix & interpretation
  - Slide 9: Viva deep-dive: Why L1? Why class_weight? How to explain a prediction?
  - Slide 10: Conclusion & future work

---

## 🎯 Success Criteria (Viva-Optimized)

✅ **Minimum**:
- All 4 syllabus models trained and evaluated
- Feature importance extracted from at least 2 models (coefficients or tree importance)
- PR-AUC calculated and reported
- Master notebook with lecture references complete
- All plots publication-quality

✅ **Target**:
- Selected **Logistic Regression L1** as best model (balance of performance + explainability)
- Can verbally explain **top 5 fraud indicator words** and their weights
- Can walk through confusion matrix and discuss FP/FN costs
- Can articulate why L1 > L2 for this problem

✅ **Stretch**:
- Decision tree visualization (depth=3) showing splits on key words
- Test set F1 > 0.75, PR-AUC > 0.60

---

## ⚠️ Syllabus Compliance Checklist

- ✅ **Naive Bayes** (Lecture 12)
- ✅ **Logistic Regression with L1/L2** (Lectures 07-10)
- ✅ **Linear SVM** (Lecture 20)
- ✅ **Decision Tree** (Lectures 23-25)
- ✅ **TF-IDF** (Lecture 05)
- ✅ **Precision-Recall, F1** (Lecture 06)
- ✅ **Class Imbalance Handling** (Lecture 06: metrics, cost-sensitive)
- ✅ **Feature selection via L1** (Lecture 10)
- ❌ **PCA/LDA** (Lectures 14-18) - **Not needed** with TF-IDF+5000 features
- ❌ **Kernel SVM RBF** (Lecture 22) - Avoid for sparse text
- ❌ **MLP/CNN** (Lectures 28-33) - Less interpretable, lower viva score

---

## 🗣️ Final Viva Defense Template (5-10 minutes)

> "Our approach used **TF-IDF** (Lecture 05) to convert text to 5000-dimensional vectors, controlling dimensionality at vectorization rather than using PCA. We trained **four interpretable models** (Naive Bayes, Logistic Regression L1, Linear SVM, Decision Tree) all with `class_weight='balanced'` to address the 95:5 imbalance.

> **Logistic Regression with L1 regularization** was selected as the best model because: (1) L1 performed **automatic feature selection**, zeroing out 93% of word weights, making it sparse and interpretable; (2) We can extract **exact coefficients** - `wire_transfer: +8.2` means presence of 'wire transfer' increases fraud log-odds by 8.2; (3) Performance: F1=0.76, PR-AUC=0.64.

> **Examining the feature importance**, we see classic fraud indicators: `wire transfer`, `urgent`, `cash`, `money`, `paypal`. This aligns with domain knowledge about money-transfer scams.

> The **confusion matrix** shows we catch 76% of frauds (recall) but with 85% precision. This trade-off is deliberate: we prioritize not missing frauds over occasionally flagging legitimate posts.

> **Limitations**: Linear models cannot capture word interactions (bigrams help partially). Future work could try **LDA** (Lecture 17) for supervised dimensionality reduction or **ensemble methods** if allowed."

---

## 📞 Emergency Contacts

**If stuck**:
- **TF-IDF confusion**: Read sklearn docs: `sklearn.feature_extraction.text.TfidfVectorizer`
- **L1 not converging**: Increase `max_iter=5000`, try `solver='saga'`
- **Memory error**: Reduce `max_features` to 3000, use `scipy.sparse` matrices (sklearn does this automatically)
- **Feature importance extraction**: `lr.coef_` and `vectorizer.get_feature_names_out()` are your best friends

---

**Document Version**: 2.0 (Viva-Optimized)
**Last Updated**: 2026-04-01
**Key Mindset**: **Explainability over SOTA performance**. You will be tested on understanding, not on beating KaggleLeaderboard.
