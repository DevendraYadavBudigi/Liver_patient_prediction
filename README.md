# Liver Patient Disease Prediction (PRCP-1007)

## Overview

This project predicts whether a patient has liver disease from routine blood test values. It was built for the healthcare domain with the aim of reducing the burden on doctors by supporting early screening. The whole workflow, from data analysis to model comparison, is contained in a single Jupyter notebook.

## Problem Statement

The project covers three tasks. The first is a complete data analysis report on the given data. The second is a predictive model built by implementing several different classifiers on the liver patient dataset. The third is an analysis showing the basis on which the final model was designed. In addition, the notebook includes a model comparison report that recommends the best model for production, and a report on the challenges faced with the data and the techniques used to handle them.

## Dataset

The project uses the Indian Liver Patient Dataset (ILPD), collected from the North East of Andhra Pradesh, India. It contains 583 patient records, of which 416 are liver patients and 167 are non-patients. About 76% of the patients are male. Any patient older than 89 is listed with the age 90.

Each record has ten input features: age, gender, total bilirubin, direct bilirubin, alkaline phosphatase, alamine aminotransferase, aspartate aminotransferase, total proteins, albumin, and the albumin to globulin ratio. The target is binary, where 1 means liver disease and 2 means no disease.

The CSV file has no header row, so the notebook assigns the column names itself when loading the data.

## Project Structure

The repository contains the notebook `PRCP-1007-LiverPatientPred.ipynb`, the dataset file `Indian_Liver_Patient_Dataset__ILPD_.csv`, and, after running the notebook, the saved model `liver_disease_model.joblib`. Keep the CSV file in the same folder as the notebook.

## Approach

The notebook begins with exploratory analysis: distributions, outliers, class balance, gender versus target, and correlations between features. It then preprocesses the data by removing 13 duplicate rows, filling the 4 missing albumin to globulin ratio values with the median, encoding gender and the target, and applying a log transform to the skewed bilirubin and enzyme columns. Outliers are deliberately kept, because extreme lab values are clinically meaningful.

Since the classes are imbalanced (about 71% versus 29%), the data is split with stratification into 80% training and 20% test sets, and stratified 5-fold cross-validation is used. Every model runs inside a pipeline of scaling, then SMOTE oversampling, then the classifier. SMOTE is placed inside the pipeline so that synthetic samples come only from training folds, which prevents data leakage.

Models are judged on recall, precision, F1 score and ROC-AUC rather than accuracy alone, because always predicting "disease" already gives about 71% accuracy. Recall carries the most weight, since missing a sick patient is the costly error.

To justify the design, the notebook includes permutation importance, Random Forest feature importance, a multicollinearity check using variance inflation factors, a confusion matrix, a repeated cross-validation stability check, and a comparison of results with and without SMOTE.

## Models Used

Ten classifiers are compared: Logistic Regression, K-Nearest Neighbours, Support Vector Machine with an RBF kernel, Gaussian Naive Bayes, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, and XGBoost when it is installed. Logistic Regression, Random Forest and Gradient Boosting are further tuned with grid search, optimising ROC-AUC under 5-fold stratified cross-validation.

## Requirements

Python 3.9 or later is recommended. The notebook needs pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn and joblib. XGBoost is optional.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib xgboost
```

## How to Run

Place the CSV file in the same folder as the notebook, start Jupyter, open `PRCP-1007-LiverPatientPred.ipynb`, and choose Run All. The hyperparameter tuning step takes a few minutes. At the end, the notebook saves the chosen model as `liver_disease_model.joblib`.

To use the saved model on new data, apply the same preprocessing as in training: encode gender as 1 for male and 0 for female, and apply the log transform (`log1p`) to the skewed columns, which are total bilirubin, direct bilirubin, alkaline phosphatase, alamine aminotransferase, aspartate aminotransferase, and the albumin to globulin ratio. Then load the model with joblib and call its predict methods.

## Results

In test runs, Logistic Regression, Naive Bayes and the tuned Random Forest were among the strongest models, with hold-out ROC-AUC of roughly 0.79 to 0.81 and accuracy of about 71 to 74%. The differences between the top models were small, within the cross-validation spread of about 0.03, so the more complex ensembles showed no clear advantage on a dataset of this size. Exact numbers will vary slightly between runs and depend on the SMOTE step, so refer to the tables printed in the notebook for the final figures.

## Conclusion and Recommendation

Logistic Regression, or whichever model leads the final comparison table, is a sensible choice for production because it is competitive, stable and easy to explain to clinicians. The decision threshold should be tuned together with clinicians to balance missed patients against false alarms.

## Limitations

The dataset is small, with about 570 records after removing duplicates, and comes from a single region. The model identifies patients well but is weak at recognising non-patients, and its overall discriminating power is moderate. It should therefore support a doctor's judgment and not replace it, and it needs external validation before any clinical use.

## Future Work

Possible next steps include validating on external data, calibrating predicted probabilities, tuning the decision threshold for higher recall, and collecting more records or additional clinical features.

## Dataset Source

The dataset is distributed with the project at the link given in the problem statement and originates from the UCI Indian Liver Patient Dataset (ILPD).
