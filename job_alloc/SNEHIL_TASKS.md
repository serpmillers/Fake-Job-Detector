# 📋 Snehil's Tasks & Responsibilities

**Role**: Data Engineer & Preprocessing Lead
**Theme**: "I build the pipeline that makes everything work"

---

## 🎯 Overall Responsibility

You own **data loading, preprocessing pipeline, and reproducibility**. Everything depends on your clean, working pipeline. If your part breaks, no one can train models.

---

## 📅 Day-by-Day Task Breakdown

### **Day 1 (April 1) - Setup & Data Understanding**

#### Task 1.1: Project Structure Setup (Priority 1)
- [ ] Create complete folder structure:
  ```bash
  mkdir -p data/{raw,processed,external}
  mkdir -p notebooks
  mkdir -p src
  mkdir -p models
  mkdir -p figures
  mkdir -p reports
  ```
- [ ] Create empty `__init__.py` in `src/`
- [ ] Create `requirements.txt` with initial dependencies (pandas, numpy, scikit-learn, matplotlib, seaborn, joblib)
- [ ] Create `.gitignore` with `__pycache__/`, `*.pyc`, `data/raw/`, `venv/`, `.ipynb_checkpoints/`

#### Task 1.2: Dataset Download & Loading (Priority 2)
- [ ] Download dataset from Kaggle (shivamb/real-or-fake-jobposting-prediction)
- [ ] Place CSV in `data/raw/fake_job_postings.csv`
- [ ] Write script `src/data_loader.py`:
  ```python
  import pandas as pd

  def load_data(path='data/raw/fake_job_postings.csv'):
      df = pd.read_csv(path)
      print(f"Dataset shape: {df.shape}")
      print(f"Columns: {df.columns.tolist()}")
      print(f"Target distribution:\n{df['fraudulent'].value_counts(normalize=True)}")
      return df
  ```

#### Task 1.3: Initial Class Imbalance Plot
- [ ] Create first viva-quality figure: `figures/class_imbalance.png`
  ```python
  import matplotlib.pyplot as plt

  counts = df['fraudulent'].value_counts()
  fig, ax = plt.subplots(figsize=(6, 4))
  ax.bar(['Genuine (0)', 'Fraud (1)'], counts.values, color=['green', 'red'])
  ax.set_title('Class Distribution: Severe Imbalance (Expected ~95% vs ~5%)', fontsize=14)
  ax.set_ylabel('Count', fontsize=12)
  for i, v in enumerate(counts.values):
      ax.text(i, v + 100, f'{v:,}', ha='center', fontsize=11)
  plt.tight_layout()
  plt.savefig('figures/class_imbalance.png', dpi=300, bbox_inches='tight')
  ```
- [ ] Save the exact fraud % in `reports/initial_stats.txt`

**Day 1 Deliverables**:
- ✅ Project structure complete
- ✅ Dataset loaded and documented
- ✅ `figures/class_imbalance.png` (viva-quality)
- ✅ `reports/initial_stats.txt` with shape, column names, target distribution

---

### **Day 2 (April 2) - Text Preprocessing Pipeline**

**You own**: All text cleaning + TF-IDF vectorization (Archie will help test)

#### Task 2.1: Text Preprocessing Function
- [ ] Create `src/preprocessing.py`
- [ ] Implement `clean_text(text)` function:
  ```python
  import re

  def clean_text(text):
      if pd.isna(text):
          return ""
      text = text.lower()
      text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
      text = re.sub(r'[^a-z\s]', ' ', text)  # Keep only letters and spaces
      text = re.sub(r'\s+', ' ', text).strip()  # Collapse whitespace
      return text
  ```
- [ ] Apply to all text columns: `title`, `description`, `requirements`, `company_profile`

#### Task 2.2: TF-IDF Vectorization with Smart Settings
- [ ] Use:
  ```python
  from sklearn.feature_extraction.text import TfidfVectorizer

  vectorizer = TfidfVectorizer(
      max_features=5000,
      min_df=5,
      max_df=0.7,
      ngram_range=(1, 2),
      stop_words='english',
      dtype=np.float32  # Save memory
  )
  ```
- [ ] **Ask Princy/Archie**: Should we combine all text fields into one or separate vectorizers? (Decision: usually combine `title + description + requirements`)
- [ ] Fit on **train only** after split!

#### Task 2.3: Categorical Encoding Support
- [ ] Prepare One-Hot Encoder for Archie to use:
  ```python
  from sklearn.preprocessing import OneHotEncoder

  cat_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=int)
  ```
- [ ] Identify categorical columns: `location`, `department`, `employment_type`, `required_experience`, `industry`
- [ ] Fill missing with `'Unknown'`

#### Task 2.4: Train/Test Split (Stratified)
- [ ] Implement `create_train_test_split(df)`:
  ```python
  from sklearn.model_selection import train_test_split

  X = df.drop('fraudulent', axis=1)
  y = df['fraudulent']

  X_train, X_test, y_train, y_test = train_test_split(
      X, y,
      test_size=0.30,
      stratify=y,
      random_state=42
  )
  ```
- [ ] Save splits: `joblib.dump(X_train, 'data/processed/X_train.pkl')` etc.

#### Task 2.5: Complete Pipeline Function
- [ ] Write `preprocess_pipeline(df_train, df_test)` that:
  1. Cleans text columns
  2. Fits TF-IDF on train, transforms both
  3. Encodes categoricals
  4. Combines sparse matrices: `hstack([tfidf_features, cat_features])`
  5. Returns `(X_train_processed, X_test_processed, y_train, y_test, vectorizer, cat_encoder)`
- [ ] Save fitted `vectorizer` and `cat_encoder` for later interpretability

**Day 2 Deliverables**:
- ✅ `src/preprocessing.py` with clean_text(), preprocess_pipeline()
- ✅ `data/processed/X_train.pkl`, `X_test.pkl`, `y_train.pkl`, `y_test.pkl`
- ✅ Fitted `models/tfidf_vectorizer.pkl`, `models/cat_encoder.pkl`
- ✅ Documented preprocessing decisions in `reports/preprocessing_choices.md`

---

### **Day 3 (April 3) - Naive Bayes & Logistic Regression**

**Support provided**: You'll help verify preprocessing works, but Archie trains models

- [ ] Help Archie debug if preprocessing pipeline errors occur
- [ ] **Optional**: Implement quick Naive Bayes baseline yourself if Archie needs help
  ```python
  from sklearn.naive_bayes import MultinomialNB

  nb = MultinomialNB(alpha=1.0)
  nb.fit(X_train, y_train)
  ```

**Day 3 Deliverables**:
- ✅ NB and LR models trained (Archie's responsibility, you support)
- ✅ Confirm pipeline produces correct shapes for sklearn

---

### **Day 4 (April 4) - Evaluation & Feature Importance Extraction**

**You own**: Extracting L1 coefficients for viva presentation

#### Task 4.1: Load Best Logistic Regression Model
- [ ] Load `models/lr_l1.pkl` (trained by Archie)
- [ ] Load `models/tfidf_vectorizer.pkl`

#### Task 4.2: Extract and Save Feature Coefficients
- [ ] Get coefficients: `coefs = lr_model.coef_[0]`
- [ ] Get feature names: `feature_names = vectorizer.get_feature_names_out()`
- [ ] Create DataFrame:
  ```python
  coeff_df = pd.DataFrame({
      'feature': feature_names,
      'coefficient': coefs
  })
  ```
- [ ] Sort by absolute value, save top 100 to `reports/top_100_coefficients.csv`
- [ ] Separate positive (fraud indicators) vs negative (genuine indicators)
  - Save `reports/top_20_fraud_words.csv` (largest positive coefs)
  - Save `reports/top_20_genuine_words.csv` (largest negative coefs)

#### Task 4.3: Generate Feature Importance Plot
- [ ] Create bar chart of **top 15 fraud words** (see viva template in IMPLEMENTATION_PLAN):
  ```python
  top_fraud = coeff_df.sort_values('coefficient', ascending=False).head(15)

  plt.figure(figsize=(10, 8))
  plt.barh(range(len(top_fraud)), top_fraud['coefficient'].values)
  plt.yticks(range(len(top_fraud)), top_fraud['feature'])
  plt.xlabel('Coefficient (Log-Odds Increase)', fontsize=12)
  plt.title('Top 15 Words Indicating Fraudulent Job (Logistic Regression L1)', fontsize=14)
  plt.gca().invert_yaxis()
  plt.tight_layout()
  plt.savefig('figures/lr_top_fraud_words.png', dpi=300, bbox_inches='tight')
  ```
- [ ] Also create for **top 15 genuine words** (most negative coefficients)

**Day 4 Deliverables**:
- ✅ `reports/top_100_coefficients.csv`
- ✅ `reports/top_20_fraud_words.csv` (print this for viva)
- ✅ `figures/lr_top_fraud_words.png` (viva-quality)
- ✅ `figures/lr_top_genuine_words.png`

---

### **Day 5 (April 5) - Final Evaluation & Model Serialization**

#### Task 5.1: Final Test Set Evaluation (with Archie)
- [ ] Load `X_test.pkl`, `y_test.pkl`
- [ ] Load best LR model
- [ ] Generate predictions: `y_pred = lr.predict(X_test)`, `y_proba = lr.predict_proba(X_test)[:, 1]`
- [ ] Calculate all metrics:
  ```python
  from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score

  f1 = f1_score(y_test, y_pred)
  pr_auc = average_precision_score(y_test, y_proba)
  precision = precision_score(y_test, y_pred)
  recall = recall_score(y_test, y_pred)
  ```
- [ ] Save to `reports/final_metrics.txt`

#### Task 5.2: Confusion Matrix (Final)
- [ ] Generate confusion matrix plot (same style as before, but for final model)
- [ ] Save as `figures/final_confusion_matrix.png`
- [ ] Write interpretation in `reports/confusion_matrix_analysis.md`:
  - TP, TN, FP, FN counts
  - Cost of FP vs FN
  - Why this balance is acceptable

#### Task 5.3: Save Final Model
- [ ] Ensure `models/best_model.pkl` contains the LR L1 model
- [ ] Ensure `models/preprocessing_pipeline.pkl` contains vectorizer + encoder
- [ ] Test loading: should work with `joblib.load()`

**Day 5 Deliverables**:
- ✅ `reports/final_metrics.txt` with F1, PR-AUC, Precision, Recall
- ✅ `figures/final_confusion_matrix.png`
- ✅ `reports/confusion_matrix_analysis.md`
- ✅ `models/best_model.pkl`, `models/preprocessing_pipeline.pkl` (final versions)

---

### **Days 6-9 (Buffer) - Documentation & Rehearsal**

#### Task 6.1: Code Documentation
- [ ] Add docstrings to all functions in `src/preprocessing.py`:
  ```python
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
  ```
- [ ] Create `README.md` in project root with:
  - Project description
  - Setup: `pip install -r requirements.txt`
  - Quick start: `python -m src.train`
  - Best model: Logistic Regression L1, metrics
  - Top 5 fraud words (copy from your CSV)

#### Task 6.2: Data & Model Verification Script
- [ ] Create `src/predict.py` that loads model and predicts on new data:
  ```python
  import joblib

  def predict_job_posting(job_title, job_description, ...):
      # Load preprocessing + model
      # Transform input
      # Return (prediction, probability)
  ```
- [ ] Test with example job posting

#### Task 6.3: Viva Rehearsal - Your Section
You will present: **"Our Preprocessing Pipeline & Feature Engineering (Lecture 05)"**

**Script outline** (2 minutes):
- "We controlled dimensionality at vectorization: max_features=5000 limits vocabulary, min_df=5 filters typos. This avoids PCA while preventing curse of dimensionality."
- "We used TF-IDF not Bag-of-Words because it downweights common words like 'job' and 'company' that appear everywhere."
- "Text was minimally cleaned (lowercase, remove HTML, stopwords) to preserve interpretability - we can show exact word weights later."
- "Categorical features were one-hot encoded. Missing values filled with 'Unknown'."
- "Train/test split was stratified to maintain 5% fraud rate in both sets (Lecture 06)."

Practice until you can say this **without reading notes**.

**Day 6-9 Deliverables**:
- ✅ All code properly documented
- ✅ `README.md` written
- ✅ `src/predict.py` working
- ✅ **Rehearsed presentation** of your section

---

## 🔥 Daily Standup Checklist (End of Each Day)

**Report to team at 7 PM daily**:

1. What did I complete today? (list actual deliverables)
2. What blocked me? (any issues, decisions needed from others)
3. What will I do tomorrow? (specific tasks)
4. Do I have any dependencies on others? (waiting for)

Example:
> "Day 1: Project structure created, dataset downloaded, class imbalance plotted. Blocked: None. Day 2: Will implement text cleaning + TF-IDF. No dependencies."

---

## 🆘 Emergency Contacts & Decision Gates

**IfTF-IDF memory error**: Reduce to `max_features=3000`
**If train/test split confusion**: Verify stratify=y maintains ~5% fraud in test
**If preprocessing breaks for Archie**: Drop everything and fix it first - you're critical path

**Decision needed from Princy/Niharika**:
- Combine text fields or separate vectorizers? (Recommend: combine)
- Include bigrams? (Recommend: yes, ngram_range=(1,2))

---

## 📦 Deliverables Checklist (End of Sprint)

**Snehil owns these final artifacts**:
- ✅ `data/processed/` with all splits saved
- ✅ `src/preprocessing.py` (clean, documented)
- ✅ `models/tfidf_vectorizer.pkl`
- ✅ `models/cat_encoder.pkl`
- ✅ `figures/class_imbalance.png` (Day 1)
- ✅ `reports/preprocessing_choices.md` (rationale for each decision)
- ✅ `reports/final_metrics.txt`
- ✅ `reports/top_20_fraud_words.csv` (from L1 coefficients)
- ✅ Confusion matrices and feature importance plots (Day 4-5)
- ✅ **Rehearsed 2-minute presentation** on preprocessing

---

**Remember**: Your preprocessing pipeline is the **foundation**. If it's buggy, the entire project fails. Double-check everything, save intermediate results, and make it reproducible.

Good luck! 🚀
