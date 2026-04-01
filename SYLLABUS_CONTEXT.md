# PRML/IML Syllabus - Machine Learning Methodologies

## Scope

This document defines the machine learning methodologies and concepts covered in the PRML/IML course ( Lectures 01-33 ). Only these techniques should be considered for implementation in projects unless explicitly extended beyond the syllabus.

---

## Lecture Topics & Methodologies

### Lecture 01: Introduction to Machine Learning
- Basic concepts: supervised vs unsupervised learning
- Types of problems: classification, regression, clustering
- Bias-variance tradeoff
- Overfitting and underfitting

### Lectures 02-03: Probability & Statistical Foundations
- Probability distributions
- Bayes' Theorem
- Maximum Likelihood Estimation (MLE)
- Maximum A Posteriori (MAP)
- Gaussian distributions
- Basic statistics for ML

### Lecture 04: k-Nearest Neighbors (k-NN)
- Instance-based learning
- Distance metrics (Euclidean, Manhattan, Minkowski)
- k-NN algorithm for classification and regression
- Curse of dimensionality
- Pros and cons of instance-based methods

### Lecture 05: Feature Representation & Normalization
- Feature extraction and engineering
- Data preprocessing
- Normalization techniques:
  - Min-Max scaling
  - Z-score standardization
  - Robust scaling
- Handling categorical features
- Text representation (bag-of-words, TF-IDF)

### Lecture 06: Classifier Evaluation Metrics
- Confusion matrix
- Accuracy, Precision, Recall, F1-score
- ROC curves and AUC
- Precision-Recall curves
- Cross-validation
- Bias-variance decomposition

### Lectures 07-08-09: Regression & Linear Models
- Simple and multiple linear regression
- Least squares estimation
- Gradient descent
- Regularization:
  - Ridge (L2)
  - Lasso (L1)
- Logistic regression for classification

### Lecture 10: Advanced Regularization & Feature Selection
- Elastic Net
- Feature selection methods
- Dimensionality considerations

### Lecture 11: Advanced Topics (content based on actual notes)

### Lecture 12: Naive Bayes Classifier
- Bayes' theorem for classification
- Naive assumption (conditional independence)
- Gaussian Naive Bayes
- Multinomial Naive Bayes
- Laplace smoothing
- Text classification applications

### Lectures 14-16: Dimensionality Reduction & PCA
- Curse of dimensionality
- Principal Component Analysis (PCA)
- Eigenvalues and eigenvectors
- Dimensionality reduction techniques
- Feature extraction vs feature selection

### Lectures 17-18: LDA & MDA
- Linear Discriminant Analysis (LDA)
- Multiple Discriminant Analysis (MDA)
- Fisher's criterion
- Class-separability measures
- Dimensionality reduction for classification

### Lecture 19: Linear Discriminant Functions
- Discriminant functions for classification
- Decision boundaries
- Linear separability

### Lecture 20: Linear Support Vector Machines (SVM)
- Maximum margin classifier
- Hard-margin SVM
- Optimization problem
- Support vectors
- Lagrangian formulation

### Lectures 21-22: Kernel Support Vector Machines
- Kernel trick
- Kernel functions (linear, polynomial, RBF, sigmoid)
- Soft-margin SVM
- Handling non-linearly separable data
- Parameters: C, gamma

### Lectures 23-25: Decision Trees
- Tree-based learning
- Splitting criteria:
  - Gini impurity
  - Information gain (entropy)
  - Gain ratio
- Decision tree construction (ID3, C4.5, CART)
- Pruning strategies
- Overfitting in trees
- Handling continuous features

### Lectures 26-27: Perceptron
- Single-layer perceptron
- Perceptron learning rule
- Convergence theorem
- Limitations of single-layer perceptrons
- Multi-class perceptron

### Lecture 28: Multi-Layer Perceptron (MLP)
- Neural network basics
- Feedforward architecture
- Activation functions (sigmoid, tanh, ReLU, softmax)
- Hidden layers and neurons
- Universal approximation theorem

### Lectures 29-30: Backpropagation
- Gradient descent for neural networks
- Backpropagation algorithm
- Chain rule application
- Weight updates
- Error propagation
- Stochastic vs batch gradient descent

### Lectures 31-33: Convolutional Neural Networks (CNN)
- Convolutional layers
- Filters/kernels
- Feature maps
- Pooling layers (max pooling, average pooling)
- CNN architecture (LeNet, AlexNet, etc.)
- Application to image data
- Translation invariance

### Lecture 34: Ensemble Methods
*(May or may not be included based on exact syllabus range 01-33)*
- Bagging
- Boosting
- Random Forests
- AdaBoost
- Gradient Boosting
- Stacking

### Lectures 35-36-37: Clustering
*(Likely beyond scope if we end at Lecture 33)*
- k-Means clustering
- Hierarchical clustering
- Agglomerative clustering
- Distance metrics for clustering
- Validation of clustering results

---

## Allowed Methodologies Summary

### Supervised Learning Algorithms
1. **k-Nearest Neighbors**
2. **Linear Regression** (Simple, Multiple)
3. **Logistic Regression**
4. **Naive Bayes** (Gaussian, Multinomial)
5. **Linear Discriminant Analysis (LDA)**
6. **Support Vector Machines** (Linear & Kernel)
7. **Decision Trees**
8. **Perceptron** (Single & Multi-class)
9. **Multi-Layer Perceptron (MLP)**
10. **Convolutional Neural Networks (CNN)**

### Dimensionality Reduction
1. **Principal Component Analysis (PCA)**
2. **Linear Discriminant Analysis (LDA)** - also used for dimensionality reduction

### Ensemble Methods (If Lecture 34 included)
1. **Random Forests**
2. **Bagging**
3. **Boosting** (AdaBoost, Gradient Boosting)

### Clustering (If Lectures 35-37 included)
1. **k-Means**
2. **Hierarchical Clustering**

### Core Concepts & Techniques
- Maximum Likelihood Estimation
- Maximum A Posteriori estimation
- Regularization (L1, L2, Elastic Net)
- Feature normalization/scaling
- Cross-validation
- Hyperparameter tuning
- Bias-variance tradeoff
- Confusion matrix metrics
- ROC-AUC
- Gradient descent
- Backpropagation

---

## Implementation Guidelines

When working on the job posting fraud detection project:

1. **Feature Engineering**: Focus on text representation (Lecture 05) - Bag-of-Words, TF-IDF for job descriptions, titles, requirements. Normalize numerical features.

2. **Model Selection**: Allowed models are those listed above. Prioritize based on:
   - Text classification strengths (Naive Bayes, Logistic Regression, SVM)
   - Ability to handle mixed data types
   - Interpretability requirements

3. **Evaluation**: Strictly use metrics from Lecture 06 (Precision, Recall, F1, ROC-AUC). Use cross-validation.

4. **Dimensionality**: If feature space is large, apply PCA (Lecture 14-16).

5. **Advanced**: For best performance, can use ensemble methods (if in scope) or neural networks (MLP, though CNN is for image data).

---

## Key Constraints

- **Text data primarily**: Job postings contain text (title, description, requirements) and categorical features (location, department, etc.)
- **Binary classification**: Genuine vs Fake
- **Class imbalance likely**: Fraudulent postings may be rare
- **Feature types**: Mix of text and categorical data

---

## Recommended Approach

Given the syllabus and problem:

1. **Baseline**: Naive Bayes (multinomial for text) - Lecture 12
2. **Better**: Logistic Regression with L1/L2 regularization - Lectures 07-09, 10
3. **Strong**: Linear or Kernel SVM - Lectures 20-22
4. **Advanced**: Ensemble (Random Forest / Gradient Boosting) - Lecture 34 if included
5. **Neural approach**: MLP - Lectures 28-30 (though simpler models often suffice for text)

---

## External Methods NOT Allowed

Unless explicitly in the syllabus above, avoid:
- Modern transformers/BERT (deep learning beyond MLP/CNN)
- Advanced gradient boosting variants (XGBoost, LightGBM) unless covered
- AutoML approaches
- Any algorithm not listed in the topics above

---

**Document Version**: 1.0
**Based on**: PRML/IML Lectures 01-33
**Project**: Job Posting Fraud Detection
**Last Updated**: 2026-04-01
