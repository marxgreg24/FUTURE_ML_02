# FUTURE_ML_02
## Telco Customer Churn Prediction System

### Overview

This Google Colab notebook implements a Churn Prediction System using the Telco Customer Churn dataset from Kaggle. The goal is to identify customers likely to churn (stop using the service) to support retention strategies in industries like telecom. The pipeline follows the machine learning lifecycle: data loading, exploration, cleaning, feature engineering, model training, evaluation, and visualization. The final model is optimized for high recall to catch at-risk customers, and results are exported for a PowerBI dashboard to provide business insights.

### Dataset





Source: Telco Customer Churn dataset (Kaggle, IBM version)



URL: Loaded from GitHub raw URL



Size: ~7,043 rows, 21 features (demographics, services, billing, churn status)



Target: Churn (binary: Yes=1, No=0)



Key Features: tenure, MonthlyCharges, TotalCharges, Contract, InternetService, etc.

### Pipeline

The notebook is structured as follows:





Library Imports:





Uses pandas, numpy, scikit-learn, xgboost, imblearn (for SMOTE), matplotlib, and seaborn for data processing, modeling, and visualization.



Data Loading:





Loads the dataset from a public URL and displays initial shape and rows.



Exploratory Data Analysis (EDA):





Inspects data types, missing values, and distributions.



Visualizes churn rate (~27% Yes, ~73% No) and key features like tenure vs. churn.



Data Cleaning:





Drops missing TotalCharges rows (~11) and irrelevant customerID.



Checks for outliers in numerical features (tenure, MonthlyCharges, TotalCharges) using 3×IQR method (no outliers found).



Encodes binary categorical features with LabelEncoder.



Feature Engineering:





One-hot encodes multi-class categorical features (e.g., Contract, InternetService).



Scales numerical features using StandardScaler.



Data Splitting:





Splits data into 80/20 train-test sets, stratified by Churn to preserve class distribution.



Class Imbalance Handling:





Applies SMOTE to oversample the minority class (Churn=Yes) in the training set, balancing classes to ~50/50.



Visualizes resampled churn distribution.



Model Training:





Trains three models: Logistic Regression, Random Forest, and XGBoost.



Uses early stopping for XGBoost to prevent overfitting.



XGBoost Hyperparameter Tuning:





Tunes XGBoost using GridSearchCV with parameters: n_estimators, max_depth, learning_rate, subsample, colsample_bytree, scale_pos_weight.



Optimizes for F1 score to balance precision and recall.



Model Evaluation:





Evaluates models on accuracy, precision, recall, F1, and ROC-AUC.



Visualizes confusion matrices and ROC curves.



Tuned XGBoost results: Accuracy: 0.7647, Precision: 0.5462, Recall: 0.6791, F1: 0.6055, ROC-AUC: 0.8247.



Threshold Tuning:





Tests classification thresholds (0.3–0.45) to boost recall to ~0.70–0.75 for better churn detection.



Outputs precision, recall, and F1 for each threshold.



Feature Importance:





Plots top 10 features from tuned XGBoost (e.g., Contract_Month-to-month, tenure).



Identifies high-risk segments (e.g., customers with >0.7 churn probability).



Export for PowerBI:





Exports predictions, probabilities, and metrics to telco_churn_predictions.csv and churn_metrics.csv.



Enables PowerBI visuals like churn probability by contract, high-risk customer slicers, and KPI cards for recall.

### Key Features





High Recall Focus: Optimized for catching churners (recall ~0.68–0.75), critical for retention campaigns.



Balanced Training: SMOTE addresses class imbalance (~27% churn).



Tuned XGBoost: Best model with ROC-AUC 0.8247, improved via hyperparameter tuning.



Business Insights: Feature importance highlights drivers like month-to-month contracts.



PowerBI Ready: Exports data for interactive dashboards with slicers and charts.

### Requirements

Run in Google Colab with the following libraries:

pip install pandas numpy scikit-learn xgboost imblearn matplotlib seaborn

### Usage





Open in Google Colab.



Run cells sequentially (install imblearn if needed: !pip install imbalanced-learn).



After running Cell 8.5 (threshold tuning), select the optimal threshold (e.g., 0.35 for recall ~0.70).



Update Cell 10 with the chosen threshold and export CSVs.



Import telco_churn_predictions.csv into PowerBI for visualization:





Bar chart: Churn probability by Contract.



Slicer: Filter Churn_Probability >0.7.



KPI: Display recall (~0.70–0.75).



Table: Show top 5 feature importances.

### Results





Tuned XGBoost Performance:





Accuracy: 0.7647



Precision: 0.5462



Recall: 0.6791



F1 Score: 0.6055



ROC-AUC: 0.8247



Business Impact: Catches ~68–75% of churners, enabling targeted retention (e.g., discounts for month-to-month customers).



Next Steps: Adjust threshold in Cell 8.5 to hit recall >0.70, or explore feature selection/ensembling if needed.

### Notes





No outliers were detected (3×IQR method), confirming the dataset’s cleanliness.



Focus on recall aligns with business goal of minimizing missed churners.



For further optimization, consider feature selection (importance >0.01) or ensembling with Random Forest.
