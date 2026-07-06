import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_excel("dataset/German Credit Data.xlsx")


# Check column names


# Encode categorical columns
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# ==========================
# CHANGE THIS AFTER YOU SEND
# THE COLUMN NAMES
# ==========================

X = df[[
    "checking account status",
    "Duration in month",
    "Credit history",
    "Purpose",
    "Credit amount",
    "Savings account/bonds",
    "employment",
    "Age in years",
    "Housing",
    "existing credits no.",
    "Job",
    "foreign worker"
]]

y = df["Category"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, y_pred))

# Save
joblib.dump(model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Model Saved Successfully")