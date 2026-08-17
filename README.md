# Dry Bean Classification Lab

## 1. Project Overview

This project implements and compares five machine learning classification models for classifying Dry Bean varieties using morphological features.

The application is developed using Python and Streamlit and provides an interactive interface to:

- Upload the test dataset.
- Select a classification model.
- Generate predictions.
- Calculate evaluation metrics.
- Display the confusion matrix.
- Display the classification report.
- Compare the performance of all five models.

## 2. Dataset

The dataset contains morphological measurements of Dry Bean samples.

Each sample contains 16 input features and one target variable (`Class`).

### Input Features

1. Area
2. Perimeter
3. MajorAxisLength
4. MinorAxisLength
5. AspectRation
6. Eccentricity
7. ConvexArea
8. EquivDiameter
9. Extent
10. Solidity
11. roundness
12. Compactness
13. ShapeFactor1
14. ShapeFactor2
15. ShapeFactor3
16. ShapeFactor4

### Target

`Class`

The target contains seven Dry Bean classes:

- BARBUNYA
- BOMBAY
- CALI
- DERMASON
- HOROZ
- SEKER
- SIRA

The test dataset used for application evaluation contains 2,709 rows and 17 columns.

## 3. Machine Learning Models

The following five classification models were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. k-Nearest Neighbors (kNN)
4. Naive Bayes
5. Random Forest

The trained models are stored as `.pkl` files in the `model` directory.

## 4. Evaluation Metrics

The application evaluates the models using:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

It also displays:

- Confusion Matrix
- Classification Report

## 5. Model Comparison

The following results were obtained on the test dataset.

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9192 | 0.9934 | 0.9197 | 0.9192 | 0.9193 | 0.9023 |
| Decision Tree | 0.8966 | 0.9363 | 0.8965 | 0.8966 | 0.8964 | 0.8750 |
| kNN | 0.9155 | 0.9811 | 0.9163 | 0.9155 | 0.9157 | 0.8978 |
| Naive Bayes | 0.7630 | 0.9644 | 0.7647 | 0.7630 | 0.7607 | 0.7143 |
| Random Forest | 0.9195 | 0.9921 | 0.9196 | 0.9195 | 0.9195 | 0.9026 |

## 6. Best Performing Model

Random Forest achieved the highest overall Accuracy, F1 Score and MCC among the five models.

Random Forest results:

- Accuracy: 0.9195
- AUC: 0.9921
- Precision: 0.9196
- Recall: 0.9195
- F1 Score: 0.9195
- MCC: 0.9026

Logistic Regression achieved the highest AUC of 0.9934.

Based on the F1 Score used for model comparison in the application, Random Forest is identified as the best performing model.

## 7. Streamlit Application

The Streamlit application provides an interactive interface where the user can:

1. Select one of the five classification models.
2. Upload `test_data.csv`.
3. Generate predictions using the selected model.
4. View evaluation metrics.
5. View the confusion matrix.
6. View the classification report.
7. Compare all five models using the Model Comparison table.

## 8. Project Structure

```text
DryBeanClassification/
│
├── app.py
├── requirements.txt
├── README.md
├── test_data.csv
│
└── model/
    ├── decision_tree.pkl
    ├── feature_names.pkl
    ├── knn.pkl
    ├── logistic_regression.pkl
    ├── naive_bayes.pkl
    └── random_forest.pkl
