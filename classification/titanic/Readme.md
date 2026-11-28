# Titanic Survival Classification

A machine learning project to predict passenger survival on the RMS Titanic using PySpark and classification algorithms.

## Dataset

- **Source:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)
- **Records:** 891 passengers (`titanic.csv`)
- **Target:** `Survived` (0 = Not Survived, 1 = Survived)

## Methods

**Data Preprocessing & Feature Engineering**
- Selected relevant passenger features.
- Created `FamilySize` and `IsAlone` features.
- Encoded categorical variables using `StringIndexer`.
- Assembled features using `VectorAssembler`.
- Split data into 80% training and 20% testing sets.

**Classification Models**
- Logistic Regression
- Decision Tree
- Gradient Boosted Tree (GBT)
- Random Forest

## Model Evaluation

Models were evaluated using Accuracy, Precision, Recall, and F1-Measure. Precision, Recall, and F1-Measure are calculated for the positive class (`Survived = 1`).

| Model | Accuracy | Precision | Recall | F1-Measure |
|---|---:|---:|---:|---:|
| Decision Tree | 0.855 | 0.850 | 0.773 | 0.810 |
| Random Forest | 0.855 | 0.850 | 0.773 | 0.810 |
| Gradient Boosted Tree | 0.819 | 0.833 | 0.682 | 0.750 |
| Logistic Regression | 0.789 | 0.763 | 0.682 | 0.720 |

### Best Model: Decision Tree & Random Forest

Both models achieved the highest accuracy of **85.54%** and F1-Measure of **0.8095**.

Their confusion matrices were identical:

| | Predicted: Not Survived | Predicted: Survived |
|---|---:|---:|
| **Actual: Not Survived** | 91 (TN) | 9 (FP) |
| **Actual: Survived** | 15 (FN) | 51 (TP) |

## Tools & Technologies

- Python
- PySpark / Spark MLlib
- Pandas
- Matplotlib
- Seaborn

