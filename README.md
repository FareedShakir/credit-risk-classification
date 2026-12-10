# Credit Risk Classification: Predicting Loan Default Risk

## Project Overview

Lending institutions face an important challenge when evaluating loan applications: determining which applicants are likely to repay their loans and which may default.

Approving applicants who eventually default can result in financial losses, while incorrectly rejecting applicants who would have repaid can mean losing potentially valuable customers.

This project explores the application of machine learning classification techniques to predict loan default risk using applicants' personal, financial, and loan-related information.

The project covers the complete machine learning workflow, from data cleaning and exploratory data analysis to feature preparation, model development, hyperparameter optimisation, and model evaluation.

## Project Structure

The repository is organised into separate notebooks, with each notebook representing a major stage of the project.

```text
credit-risk-classification/
│
├── data/
│
├── notebooks/
│   ├── cleaning.ipynb
│   ├── data split.ipynb
│   ├── eda.ipynb
│   ├── ModellingA.ipynb
│   └── Modelling_B.ipynb
│
├── .gitignore
├── README.md
└── requirements.txt
```

| File/Folder | Description |
|---|---|
| `data/` | Contains the dataset used for the analysis, subject to repository availability. |
| `notebooks/cleaning.ipynb` | Handles data cleaning, validation, and preparation. |
| `notebooks/data split.ipynb` | Separates the dataset into training and testing subsets using stratified sampling. |
| `notebooks/eda.ipynb` | Explores distributions, relationships, patterns, and data quality. |
| `notebooks/ModellingA.ipynb` | First modelling experiment using income and loan amount as separate features. |
| `notebooks/Modelling_B.ipynb` | Second modelling experiment using the corrected loan-to-income ratio. |
| `.gitignore` | Specifies files and folders Git should exclude from version control. |
| `README.md` | Documents the project, workflow, and findings. |
| `requirements.txt` | Lists the Python packages required to run the project. |

## Project Objectives

The major objectives of this project are to:

- Investigate the characteristics of loan applicants through exploratory data analysis.
- Identify and address missing values, duplicates, and logically inconsistent records.
- Explore relationships between applicant characteristics and loan default.
- Prepare relevant features for machine learning.
- Develop and compare multiple classification algorithms.
- Evaluate model performance using appropriate classification metrics.
- Investigate alternative feature representations and their effect on predictive performance.

## Dataset

**Source:** [Credit Risk Dataset – Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)

The dataset contains information about loan applicants, including personal characteristics, financial circumstances, and loan details.

Some of the relevant variables include:

| Feature | Description |
|---|---|
| `person_age` | Age of the loan applicant. |
| `person_income` | Annual income of the applicant. |
| `person_emp_length` | Length of the applicant's employment in years. |
| `person_home_ownership` | Applicant's home ownership status. |
| `loan_amnt` | Amount of money requested. |
| `loan_int_rate` | Interest rate associated with the loan. |
| `loan_intent` | Purpose of the loan. |
| `loan_percent_income` | Loan amount expressed as a proportion of annual income. |
| `loan_status` | Target variable indicating whether the applicant defaulted. |

### Target Variable

The prediction target is `loan_status`, a binary variable:

- `0` – Non-default: The borrower did not default.
- `1` – Default: The borrower defaulted.

The dataset has an imbalanced class distribution, with non-default cases representing approximately 71% of observations and default cases approximately 29%.

This imbalance makes it important to consider metrics beyond accuracy when evaluating the models.

## Data Preparation and Cleaning

Several data cleaning and validation procedures were performed to improve data quality and ensure that the information used for modelling was reasonably consistent.

### 1. Duplicate Records

Duplicate observations were identified and removed to prevent repeated records from unnecessarily influencing the analysis and model training.

### 2. Age Validation

Records containing applicants older than 100 years were excluded as part of the age-related data validation process.

### 3. Employment Length Validation

A logical consistency rule was applied to the relationship between an applicant's age and employment length.

For this project, 14 years was adopted as the assumed minimum working age. Consequently, an applicant's employment length was expected not to exceed:

`person_age - 14`

For example, an applicant aged 25 could not reasonably have more than 11 years of employment experience under this assumption.

Records violating this condition were treated as inconsistent and excluded.

This is a project-specific data validation assumption, not a universal rule about the age at which people begin working.

### 4. Missing Employment Information

Missing employment-length values were handled through median imputation.

An additional indicator, `NO_emp_length`, was retained to distinguish applicants whose original employment information was missing from those with reported values.

This allowed the project to retain useful observations while preserving information about missingness.

### 5. Missing Interest Rates

Records with missing `loan_int_rate` values were removed rather than assigning potentially misleading replacement values.

### 6. Loan-to-Income Ratio Investigation

During data validation, inconsistencies were identified in the original `loan_percent_income` feature.

Since this variable represents the relationship between loan amount and annual income, its values were investigated against a recomputed ratio:

**Loan-to-Income Ratio = Loan Amount / Annual Income**

A corrected version of the feature was created for further analysis.

Rather than assuming that the original values were reliable, two alternative feature representations were investigated during modelling.

## Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset before model development.

The analysis covered:

- **Univariate analysis:** Examining individual variables and their distributions.
- **Bivariate analysis:** Investigating relationships between individual features and loan default.
- **Multivariate analysis:** Exploring patterns involving multiple variables.
- **Outlier and data-quality investigation:** Identifying unusual values and inconsistencies that could affect the analysis.

The EDA stage helped develop an understanding of borrower characteristics and informed subsequent data preparation and modelling decisions.

## Modelling Approach

The modelling task was approached as a binary classification problem.

The dataset was divided into training and testing subsets using stratified sampling to preserve the original proportion of default and non-default cases.

Four classification algorithms were investigated:

| Model | Description |
|---|---|
| Logistic Regression | A linear classification algorithm used as a baseline. |
| Decision Tree | Captures non-linear relationships through decision rules. |
| Random Forest | Combines multiple decision trees to improve predictive performance. |
| XGBoost | Uses gradient boosting to build an ensemble of decision trees. |

### Feature Preparation

Different preprocessing techniques were applied depending on the algorithm.

- Numerical features used in Logistic Regression were standardised because the algorithm can be sensitive to differences in feature scales.
- Tree-based models were trained without numerical standardisation because their splitting decisions generally do not require features to share the same scale.
- Categorical variables were encoded into numerical representations using one-hot encoding.
- Preprocessing operations were incorporated into modelling pipelines where appropriate to maintain consistency and reduce the risk of data leakage.

### Model Evaluation

The models were evaluated using the following classification metrics:

- **Accuracy:** The overall proportion of correct predictions.
- **Precision:** Of all applicants predicted to default, the proportion who actually defaulted.
- **Recall:** Of all applicants who actually defaulted, the proportion correctly identified by the model.
- **F1-score:** A combined measure of precision and recall.

Recall received particular attention because failing to identify an applicant who eventually defaults represents an important risk in a lending environment.

However, precision was also considered because incorrectly classifying reliable borrowers as defaulters can result in unnecessary rejection of loan applications.

Cross-validation and hyperparameter optimisation were also used to investigate model performance and improve model configurations.

## Modelling Experiments

Two modelling experiments were conducted to investigate how different representations of related financial information influence predictive performance.

### Experiment A: Income and Loan Amount

The first experiment retained `person_income` and `loan_amnt` as separate features.

The original `loan_percent_income` feature and its diagnostic/corrected versions were excluded from this experiment.

The intention was to allow the models to learn directly from applicants' income and requested loan amounts.

### Experiment B: Corrected Loan-to-Income Ratio

The second experiment used the corrected loan-to-income ratio instead of the separate `person_income` and `loan_amnt` features.

This experiment investigated whether representing the relationship between loan amount and income as a single feature would produce different predictive results.

The two experiments provided an opportunity to examine how feature representation affects the performance of classification algorithms.

## Model Performance and Results

The models were evaluated on their respective held-out test sets.

### Experiment A Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 84.98% | 76.12% | 47.78% | — |
| Random Forest | 85.47% | 63.93% | **80.26%** | 71.17% |
| Decision Tree | 91.23% | 91.30% | 67.15% | 77.39% |
| XGBoost | **92.85%** | **91.21%** | 75.26% | **82.47%** |

**Key observation:**

XGBoost achieved the strongest overall performance in terms of accuracy, precision, and F1-score. Random Forest, however, achieved the highest recall, identifying a greater proportion of actual defaulters.

This highlights the trade-off between identifying more potential defaulters and avoiding false alarms.

### Experiment B Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.07% | 76.73% | 54.05% | — |
| Random Forest | 88.14% | 74.94% | **70.51%** | 72.65% |
| Decision Tree | **90.96%** | **93.42%** | 64.05% | 75.99% |
| XGBoost | 90.75% | 88.11% | 67.76% | **76.61%** |

**Key observation:**

Decision Tree achieved the highest accuracy and precision, while Random Forest achieved the highest recall.

XGBoost achieved the highest F1-score, indicating a stronger balance between precision and recall among the models evaluated in this experiment.

### Overall Findings

The experiments demonstrate that changing how related financial information is represented can influence model performance.

There is no single metric that completely describes a model's suitability for credit-risk assessment.

In particular:

- Random Forest consistently demonstrated competitive recall, making it useful when identifying as many potential defaulters as possible is a priority.
- XGBoost demonstrated stronger overall balance in the evaluated experiments, particularly in terms of F1-score.
- Decision Tree produced high precision, but its lower recall means it missed a larger proportion of actual defaulters.

These findings show why model selection should consider the consequences of false positives and false negatives rather than relying on accuracy alone.

## Conclusion

This project demonstrates the application of machine learning techniques to loan default prediction, from initial data exploration and cleaning to feature preparation, model development, and performance evaluation.

The two modelling experiments provided useful insight into how feature representation influences classification performance.

Although XGBoost demonstrated strong overall performance, Random Forest achieved higher recall in both experiments. The final model choice therefore depends on the relative importance of identifying potential defaulters versus avoiding the incorrect classification of reliable borrowers.

The project also highlights the importance of data quality, sensible assumptions, appropriate preprocessing, and evaluation beyond accuracy when developing classification systems.



## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook
- Git and GitHub

