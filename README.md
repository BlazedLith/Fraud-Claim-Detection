# Real-Time Fraud Detector

An AI/ML solution for detecting fraudulent insurance claims in the BFSI (Banking, Financial Services, and Insurance) sector. This project addresses the critical problem of insurance fraud, which costs billions of dollars annually, using machine learning to identify suspicious claims while minimizing false alarms for investigators.

## Overview

Insurance fraud detection is challenging due to severe class imbalance in datasets. This project builds a classification model that maximizes fraud detection (recall) while maintaining acceptable precision to keep false positives manageable for human reviewers.

## Key Results

- **Best Model:** XGBoost Classifier with tuned threshold of 0.1
- **Recall:** 91% (catches 91% of fraudulent claims)
- **Precision:** 29% (acceptable false alarm rate for investigators)
- **F1-Score:** 0.44

## Dataset

The dataset contains approximately 12,000 insurance claim records with features including:

- Driver demographics (age, gender, marital status)
- Vehicle information (category, price, age)
- Claim details (amount, injury component, accident site)
- Policy information (deductible, premium)
- Claim outcome (fraud reported: Y/N)

## Methodology

### 1. Data Cleaning
- Removed invalid date entries (14 rows)
- Standardized column names to snake_case
- Handled missing values using mode imputation
- Removed outliers (ages > 100, negative income values)
- Final dataset: 11,986 clean records

### 2. Feature Engineering
- **Extracted temporal features:** claim_month, claim_day_of_year
- **Created ratio-based features:**
  - claim_to_income_ratio: total_claim / annual_income (strong fraud indicator)
  - claim_to_vehicle_price_ratio: total_claim / vehicle_price
  - injury_claim_ratio: injury_claim / total_claim
- **Removed features:** claim_number, zip_code, days_open, form_defects (data leakage)

### 3. Class Imbalance Handling
- **SMOTE:** Synthetic Minority Over-sampling Technique for balanced training
- **Class Weighting:** XGBoost scale_pos_weight parameter (3.07 ratio)
- **Threshold Tuning:** Optimized decision boundary at 0.1 instead of default 0.5

### 4. Preprocessing
- Train-test split: 70% / 30% with stratified sampling
- StandardScaler for numerical features
- OneHotEncoder for categorical features

### 5. Model Comparison

| Model | Strategy | Threshold | Precision | Recall | F1-Score |
|-------|----------|-----------|-----------|--------|----------|
| Logistic Regression | SMOTE | 0.5 | 0.31 | 0.66 | 0.42 |
| XGBoost | SMOTE | 0.5 | 0.52 | 0.20 | 0.29 |
| Random Forest | class_weight | 0.1 | 0.28 | 0.99 | 0.44 |
| **XGBoost** | **scale_pos_weight** | **0.1** | **0.29** | **0.91** | **0.44** |

## Usage

### Requirements
```
pandas
numpy
scikit-learn
xgboost
imbalanced-learn
matplotlib
seaborn
```

### Installation
```bash
pip install -r requirements.txt
```

### Running the Model
```python
# Load and preprocess data
df = pd.read_csv('insurance_claims.csv')
# See Insurance_Fraud_Detection.ipynb for complete pipeline

# Train XGBoost model with optimal parameters
model = XGBClassifier(scale_pos_weight=3.07, random_state=42)
model.fit(X_train, y_train)

# Make predictions with tuned threshold
y_pred = (model.predict_proba(X_test)[:, 1] > 0.1).astype(int)
```

## Project Structure

```
.
├── Insurance_Fraud_Detection.ipynb  # Complete analysis and model training
├── The-Real-Time-Fraud-Detector.docx # Detailed documentation
├── Real-Time-Fraud-Detector-Final.pptx # Presentation
└── README.md
```

## Key Insights

1. **claim_to_income_ratio** is the strongest predictor of fraud
2. Fraudulent claims tend to have lower annual_income, suggesting financial stress
3. Certain accident sites show higher fraud incidence
4. Threshold tuning is critical for imbalanced datasets
5. Recall of 91% means only 9% of fraudulent claims slip through

## Trade-offs

The model prioritizes catching fraudulent claims (high recall) over minimizing false alarms (moderate precision). This is intentional, as missed fraud is more costly than investigating some legitimate claims. The 29% precision still provides investigators with a manageable workload.

## Team

- **Abrar Nasir Jaffari** - Founder & CEO, Technical Vision
- **Wasiq Amir** - Blockchain Lead, Data Science
- **Noshair Wan Ahmad** - Cybersecurity Researcher, Adversarial Defense

## Challenges Addressed

- Severe class imbalance (far more legitimate claims than fraudulent ones)
- Data leakage prevention (removed forward-looking features)
- Model interpretability for investigator trust
- Threshold optimization for business requirements

## License

This project is provided as-is for educational and research purposes.

## Notes

The model achieves a strong balance between detection and precision through careful data engineering and class imbalance handling. While precision is moderate at 29%, this reflects the deliberate strategy to minimize missed fraud detection at the cost of investigating some additional legitimate claims.
