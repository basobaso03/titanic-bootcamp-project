# Titanic Survival Prediction — Advanced Data Science Project

> **Bootcamp Capstone Project** | Machine Learning with Python  
> Tools: Pandas · NumPy · Seaborn · Matplotlib · Scikit-learn

---

## Project Overview

The Titanic disaster of 1912 is one of the most well-known maritime tragedies in history.  
This project uses the real passenger manifest data to build a machine learning model that **predicts whether a passenger survived or not**, based on features such as age, sex, ticket class, and family information.

The goal is to demonstrate the **complete data science workflow** — from raw data to a deployable predictive model — while applying advanced techniques beyond the bootcamp baseline.

---

## Bootcamp Foundation

This project was built on tools and concepts taught during the Data Science Bootcamp:

| Library | Purpose |
|---|---|
| **Pandas** | Data loading, cleaning, and feature engineering |
| **NumPy** | Numerical transformations (log scaling) |
| **Seaborn** | Statistical data visualizations |
| **Matplotlib** | Chart rendering and styling |
| **Scikit-learn** | Machine learning (Logistic Regression, StandardScaler, metrics) |

The baseline requirements — Logistic Regression, Accuracy Score, Confusion Matrix, and features like Age, Sex, Pclass, Fare, and FamilySize — were all implemented and **extended significantly**.

---

## Advanced Achievements

The following advanced techniques were applied on top of the bootcamp baseline:

### 1. Grouped Age Imputation (instead of global mean/median)
Missing `Age` values were filled using **grouped medians** calculated per `Pclass × Sex` combination. This preserves realistic age distributions (e.g., 3rd-class males vs 1st-class females have very different age profiles).

### 2. Regex-based Title Extraction
Passenger titles (Mr., Mrs., Miss., Master, etc.) were extracted from the `Name` column using **regular expressions**. Rare titles (appearing < 10 times) were collapsed into an `"Other"` category, producing a clean 5-category `Title` feature that captures social status — a strong survival predictor.

### 3. One-Hot Encoding (instead of ordinal mapping)
`Sex` and `Embarked` were encoded using **One-Hot Encoding** instead of simple 0/1 mapping. This avoids implying artificial ordinal relationships between categories.

### 4. Categorical Family Groups
`FamilySize` (= SibSp + Parch + 1) was further transformed into a `Family_Group` categorical feature:
- **Alone** — travelling solo (FamilySize = 1)
- **Small** — small family (FamilySize 2–4)
- **Large** — large group (FamilySize 5+)

### 5. Logarithmic Fare Transformation
The `Fare` column has extreme right-skew and massive outliers (values up to 512). A **log transformation** (`np.log1p`) was applied to compress the scale and make it more suitable for Logistic Regression.

### 6. StandardScaler on Continuous Features
`Age` and transformed `Fare` were normalized using **StandardScaler** to ensure fair weighting during model training.

### 7. Extended Evaluation Metrics
Model evaluation goes beyond accuracy to include **Precision, Recall, and F1-Score**, which are essential when class balance matters (in this dataset, ~62% didn't survive vs ~38% survived).

---

## Results

The Logistic Regression model was trained on 80% of the data (712 passengers) and tested on 20% (179 passengers).

| Metric | Score |
|---|---|
| **Accuracy** | **84.36%** |
| **Precision** | **81.54%** |
| **Recall** | **76.81%** |
| **F1-Score** | **79.10%** |

### Detailed Class Report

|  | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Not Survived | 0.86 | 0.89 | 0.88 | 110 |
| Survived | 0.82 | 0.77 | 0.79 | 69 |
| **Weighted Avg** | **0.84** | **0.84** | **0.84** | 179 |

> The model correctly identifies 84% of passengers and maintains strong precision/recall balance for both classes.

---

## Visualizations

All charts are saved in the `images/` directory.

| # | File | Description |
|---|---|---|
| 1 | `01_survival_by_sex.png` | Bar chart — Survival rate by Sex |
| 2 | `02_age_distribution.png` | Histogram — Age distribution of passengers |
| 3 | `03_fare_by_pclass.png` | Box plot — Fare distribution across Pclass |
| 4 | `04_confusion_matrix.png` | Heatmap — Confusion Matrix of model predictions |

---

## Repository Structure

```
Titanic project/
├── data/
│   └── titanic.csv              ← Raw Titanic dataset (891 passengers)
├── src/
│   └── titanic_analysis.py      ← Full preprocessing, EDA, modelling pipeline
├── images/
│   ├── 01_survival_by_sex.png
│   ├── 02_age_distribution.png
│   ├── 03_fare_by_pclass.png
│   └── 04_confusion_matrix.png
└── README.md                    ← This file (project report)
```

---

## How to Run

```bash
# Install dependencies (first time only)
pip install pandas numpy matplotlib seaborn scikit-learn

# Run the full pipeline
python src/titanic_analysis.py
```

All outputs (visualizations + console metrics) are generated automatically.

---

## Key Insights

- **Women survived at 74%** vs men at only **18%** — the strongest single predictor
- **1st class passengers** paid significantly more and had far higher survival chances
- **Travelling alone** was a disadvantage; small families had the best survival rates
- **Children** (identified via "Master" title) had notably higher survival rates than adult males

---

## What I Learned

Working through this project reinforced and extended several key data science skills:

- **Data is never clean** — 20% of passengers had missing ages, and the Cabin column was nearly 77% empty. Learning to handle this intelligently (grouped imputation vs. dropping) makes a real difference in model quality.

- **Feature engineering matters more than the model** — The biggest performance gains came from extracting the `Title` feature and creating `Family_Group`, not from tweaking algorithm parameters. Good features beat complex models.

- **One metric is never enough** — Accuracy alone looked great at 84%, but checking Precision and Recall revealed that the model was slightly better at identifying non-survivors than survivors. This is critical in any real scenario where both types of errors have different costs.

- **Encoding choices have mathematical consequences** — Ordinal encoding implies a ranked relationship (female > male numerically), while One-Hot Encoding treats categories as truly independent. Using the right encoding prevents the model from learning false patterns.

- **Log transformation is a practical tool** — The Fare column ranged from £0 to £512. Without transformation, those outliers would dominate the model's learning. The log transform compressed the range without losing the relative differences.

- **Regex is a data scientist's tool too** — Extracting structured information (titles) from free-text fields like passenger names is a common real-world task that regex handles efficiently.

---

## Business Context

The techniques used in this project map directly to real business problems across multiple industries:

### Insurance & Risk Assessment
Insurance companies predict claim likelihood using the same classification pipeline — demographic features, categorical encoding, and logistic regression. The evaluation approach (precision vs. recall tradeoff) is especially important: a model that misses high-risk individuals is more costly than one that flags too many.

### Customer Churn Prediction
Telecom and SaaS companies model whether a customer will cancel their subscription. The `Family_Group` analogy applies — customers travelling as part of a group (corporate accounts) behave very differently from solo users. Feature grouping and title/role extraction from account names are standard preprocessing steps.

### Loan Default Prediction
Banks use similar models to decide whether to approve loans. The grouped imputation technique (filling missing income by job type and region, rather than a global average) is best practice in financial modelling. The class imbalance problem is even more pronounced — defaults are rare, making Precision and Recall metrics critical.

### Healthcare — Patient Outcome Prediction
Hospitals predict patient readmission or deterioration risk using structured patient records. The same pipeline applies: clean missing vitals by patient group, engineer features from notes (equivalent to title extraction), and evaluate with F1-Score because false negatives (missing a high-risk patient) carry serious clinical consequences.

### Hiring & HR Analytics
HR teams use survival analysis and classification to predict employee attrition. Features like team size (analogous to FamilySize), role seniority (analogous to Title), and compensation (analogous to Fare with outliers) are standard inputs.

---

## Conclusion

This project demonstrates the full data science lifecycle applied to a real-world classification problem. By going beyond the bootcamp baseline — with regex-based feature extraction, grouped imputation, log transformation, and thorough evaluation metrics — the model achieves **84.4% accuracy** while remaining interpretable and well-evaluated across all classes.
