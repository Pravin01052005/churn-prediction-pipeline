import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, classification_report

def load_and_engineer_data(filepath):
    df = pd.read_csv(filepath)
    
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].apply(lambda x: 1 if str(x).strip() == 'Yes' else 0)

    # Feature Engineering (3 new features)
    df['TenureGroup'] = pd.cut(
        df['tenure'], 
        bins=[-1, 12, 24, 48, 72], 
        labels=['0-1 yr', '1-2 yrs', '2-4 yrs', '4+ yrs']
    )
    df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    existing_services = [col for col in service_cols if col in df.columns]
    df['TotalServices'] = df[existing_services].apply(
        lambda row: sum(1 for val in row if str(val).lower() not in ['no', 'no internet service', 'no phone service']), 
        axis=1
    )
    
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    return df

def main():
    data_path = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please place your dataset there.")
        return

    print("Loading and engineering features...")
    df = load_and_engineer_data(data_path)
    
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    models = {
        'LogisticRegression': (LogisticRegression(max_iter=1000, random_state=42), {
            'classifier__C': [0.01, 0.1, 1.0, 10.0]
        }),
        'RandomForest': (RandomForestClassifier(random_state=42), {
            'classifier__n_estimators': [50, 100],
            'classifier__max_depth': [5, 10, None]
        }),
        'XGBoost': (XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42), {
            'classifier__n_estimators': [50, 100],
            'classifier__learning_rate': [0.01, 0.1]
        })
    }
    
    best_score = 0.0
    best_pipeline = None
    best_model_name = ""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    print("\nTraining and tuning models...")
    for name, (model, params) in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        grid_search = GridSearchCV(pipeline, params, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        score = grid_search.best_score_
        print(f"[{name}] Best CV ROC-AUC: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_pipeline = grid_search.best_estimator_
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with CV ROC-AUC: {best_score:.4f}")
    
    # Test evaluation
    y_pred_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"Test ROC-AUC: {test_roc_auc:.4f}")
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_pipeline, 'models/best_churn_model.pkl')
    print("Model saved successfully to models/best_churn_model.pkl")

if __name__ == '__main__':
    main()