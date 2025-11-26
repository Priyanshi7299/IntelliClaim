# train_model.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from pathlib import Path

CSV_PATH = Path("life_claims_dataset.csv")  # same filename

df = pd.read_csv(CSV_PATH)

# Ensure Claim_Limit exists
if "Claim_Limit" not in df.columns:
    raise RuntimeError("Claim_Limit column not found. Run generate_claim_limit.py first.")

# Create target from business rule to make sure model learns rule-consistent label
# If your dataset already had Claim_Status and you want to keep it, you could skip this,
# but we recompute to ensure alignment:
df["Claim_Status"] = df.apply(lambda r: "Approved" if (r.get("Claim_Amount", 0) <= r.get("Claim_Limit", 0)) else "Rejected", axis=1)

# Columns to use
# Drop policy identifier columns and any obviously irrelevant columns (adjust if needed)
drop_cols = ["Policy_Number"] if "Policy_Number" in df.columns else []
target_col = "Claim_Status"

# Categorical columns you'll encode — update if your dataset differs
categorical_cols = [c for c in [
    "Policy_Type", "Premium_Payment_Status", "Nominee_Relation", "Cause_of_Claim", "Documents_Submitted"
] if c in df.columns]

# Build encoders
label_encoders = {}
for col in categorical_cols + [target_col]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Select features (all except target and dropped)
X = df.drop(columns=drop_cols + [target_col], errors="ignore")
y = df[target_col]

# Handle imbalance with SMOTE (only if classes imbalanced)
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_res)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_res, test_size=0.2, random_state=42, stratify=y_res)

# Train Random Forest
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoders[target_col].classes_))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model, encoders, scaler
pickle.dump(model, open("claim_model.pkl", "wb"))
pickle.dump(label_encoders, open("label_encoders.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Saved claim_model.pkl, label_encoders.pkl, scaler.pkl")