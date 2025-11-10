# 💳 Credit Card Fraud Detection using Logistic Regression

## 📘 Overview

This project focuses on detecting fraudulent credit card transactions using **Machine Learning**, specifically **Logistic Regression**. The dataset used is highly imbalanced — most transactions are legitimate, with only a small fraction being fraudulent.
To address this, **under-sampling** was applied to balance the dataset before training the model.

---

## 🧠 Project Objective

The goal is to:

* Identify fraudulent transactions from real-world credit card data.
* Handle data imbalance effectively.
* Train and evaluate a **Logistic Regression** model for classification.

---

## 📂 Dataset

The dataset used is `creditcard.csv`, which contains credit card transactions made by European cardholders in September 2013.

**Key Points:**

* Total transactions: 284,807
* Fraudulent transactions: 492
* Features: 30 (28 PCA transformed features, Time, and Amount)
* Target variable:

  * `0` → Normal transaction
  * `1` → Fraudulent transaction

---

## ⚙️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn (sklearn)**

---

## 🧩 Steps Involved

### 1. Importing Libraries

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
```

### 2. Data Loading and Exploration

* Loaded the dataset using `pandas.read_csv()`.
* Checked for missing values and data types.
* Displayed statistical summaries for transaction amounts.

### 3. Data Analysis

* Compared **legitimate** and **fraudulent** transactions.
* Found that the dataset is **highly imbalanced**.
* Created separate datasets for `legit` and `fraud` transactions.

### 4. Handling Imbalance with Under-Sampling

* Randomly selected **492 legitimate transactions** (equal to the number of fraudulent ones).
* Combined the two sets to create a **balanced dataset**.

```python
legit_sample = legit.sample(n=492)
new_dataset = pd.concat([legit_sample, fraud], axis=0)
```

### 5. Splitting Features and Target

* Independent variables: all columns except `Class`
* Target variable: `Class`

```python
x = new_dataset.drop(columns='Class', axis=1)
y = new_dataset['Class']
```

### 6. Splitting Data for Training and Testing

```python
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=2)
```

### 7. Model Training

Trained the **Logistic Regression** model using the training dataset.

```python
model = LogisticRegression()
model.fit(x_train, y_train)
```

### 8. Model Evaluation

Calculated accuracy on both training and testing datasets.

```python
training_accuracy = accuracy_score(model.predict(x_train), y_train)
testing_accuracy = accuracy_score(model.predict(x_test), y_test)
```

---

## 📊 Results

| Metric            | Accuracy                                    |
| ----------------- | ------------------------------------------- |
| Training Accuracy | ~ (depends on run, generally around 93–95%) |
| Testing Accuracy  | ~ (around 91–94%)                           |

The model performs well in detecting fraudulent transactions after balancing the data.

---

## 💡 Key Insights

* Logistic Regression works effectively for **binary classification problems** like fraud detection.
* **Under-sampling** balances the dataset but may reduce the amount of legitimate transaction data used.
* Accuracy is high, but in real-world scenarios, other metrics like **precision**, **recall**, and **F1-score** should also be considered.

---

## 🚀 Future Improvements

* Use **SMOTE (Synthetic Minority Oversampling Technique)** instead of under-sampling.
* Implement **ensemble methods** (e.g., Random Forest, XGBoost).
* Apply **deep learning models** for improved performance.
* Evaluate using **ROC-AUC** and **Confusion Matrix** for better insight.

---

## 👤 Author

**Almeen**
📍 Junior Data Scientist | AI & Machine Learning Enthusiast
📧 [almeenzahra18@gmail.com]
🌐 [https://github.com/almeen18]

