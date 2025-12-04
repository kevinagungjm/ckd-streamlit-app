import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# --- Load dataset ---
df = pd.read_csv("kidney_disease.csv")

# --- Subset fitur ---
numeric_features = ['sg','al','bgr','hemo']
categorical_features = ['pc','htn','dm']

# --- Imputasi sederhana ---
df[numeric_features] = df[numeric_features].apply(pd.to_numeric, errors='coerce')
for col in numeric_features:
    df[col].fillna(df[col].median(), inplace=True)

for col in categorical_features:
    df[col] = df[col].astype(str).str.strip().str.lower()
    df[col].fillna('no', inplace=True)

# --- Preprocessor ---
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop='first')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# --- Pipeline Random Forest ---
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# --- Target ---
y = df['classification'].astype(str).str.strip().str.lower()
y = y.replace({'ckd':'1','notckd':'0'}).astype(int)

X = df[numeric_features + categorical_features]

# --- Train model ---
pipeline.fit(X, y)

# --- Simpan pipeline ke file ---
joblib.dump(pipeline, "ckd_rf_pipeline.pkl")
print("Pipeline Random Forest berhasil disimpan sebagai 'ckd_rf_pipeline.pkl'")
