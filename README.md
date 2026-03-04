# Customer Churn Prediction (Machine Learning)

## 📌 Project Overview

This project aims to predict customer churn using a full Machine Learning pipeline, including:

- Exploratory Data Analysis (EDA)
- Feature Engineering
- Supervised Discretization
- Random Forest with Hyperparameter Tuning
- Out-of-Time (OOT) Validation
- ROC-AUC Evaluation

The objective is to simulate a real-world churn modeling scenario commonly found in banking, fintech and subscription businesses.

---

## 📊 Dataset

The dataset contains historical customer information including behavioral and transactional variables, as well as a binary target variable:

- `flagChurn` → 1 = customer churned, 0 = customer retained
- `dtRef` → time reference used for Out-of-Time validation
- `Activity` frequency metrics
- `Recency-related` variables
- `Engagement` volume indicators

---

## 🧠 Methodology

The project follows a structured modeling approach:

### 1️⃣ Data Split Strategy
- Temporal split using `dtRef`
- Out-of-Time (OOT) validation set
- Train/Test split with stratification

### 2️⃣ Exploratory Data Analysis
- Target distribution analysis
- Missing value analysis
- Statistical summary by churn group
- Distribution visualization (histograms)

### 3️⃣ Feature Engineering
- Feature selection using Decision Tree importance
- Supervised discretization (DecisionTreeDiscretiser)
- One-hot encoding

### 4️⃣ Modeling
- Random Forest classifier
- Hyperparameter tuning via GridSearchCV
- ROC-AUC as primary evaluation metric

---

## 📈 Model Evaluation

The model was evaluated on:

- Training set
- Test set
- Out-of-Time (OOT) set

Performance metric used:
- ROC-AUC
- training AUC: 84.78
- Testing AUC: 82.60
- oot AUC: 83.56

This approach ensures model stability and prevents temporal data leakage.

---

## 🚀 How to Run

1. Clone the repository:
git clone https://github.com/your-username/churn-prediction-ml.git

2. Install dependencies:
pip install -r requirements.txt

3. Run training:
python train.py

4. Run prediction:
python predict.py

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- Feature-engine
- Matplotlib

---

## 🎯 Key Learning Points

- Importance of Out-of-Time validation in churn modeling
- Handling skewed distributions and extreme values
- Building full ML pipelines with preprocessing + model
- Evaluating classification models beyond accuracy

---

## 👨‍💻 Author

Daniel Lourenzano  
Computer Engineering Student
