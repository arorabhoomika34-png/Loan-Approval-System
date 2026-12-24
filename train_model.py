import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib
import os
import sys

# ======================
# 1. LOAD DATA
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_NAME = "Loan-Approval-Prediction.csv"
csv_path = os.path.join(BASE_DIR, CSV_NAME)

# If CSV not found next to script, search common locations
if not os.path.exists(csv_path):
    search_dirs = [
        os.getcwd(),
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~/Desktop"),
        r"C:\Users\Computer\Downloads",
    ]
    for d in search_dirs:
        candidate = os.path.join(d, CSV_NAME)
        if os.path.exists(candidate):
            csv_path = candidate
            break

# If still not found, ask user to type the path
if not os.path.exists(csv_path):
    print(f"\n⚠️  Could not find '{CSV_NAME}' automatically.")
    print("Please paste the full path to the CSV file and press Enter.")
    print(r"Example: C:\Users\Computer\Downloads\Loan-Approval-Prediction.csv")
    csv_path = input("Path: ").strip().strip('"').strip("'")

if not os.path.exists(csv_path):
    print(f"\n❌ File not found: {csv_path}")
    print("Make sure the CSV file exists and try again.")
    sys.exit(1)

print(f"\n✅ Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

df.columns = df.columns.str.strip()
df = df.ffill()

if "Loan_ID" in df.columns:
    df = df.drop("Loan_ID", axis=1)

# ======================
# 2. CLEAN TARGET
# ======================
print("Original target distribution:")
print(df["Loan_Status"].value_counts())

df["Loan_Status"] = df["Loan_Status"].astype(str).str.strip().str.lower()
df = df[df["Loan_Status"].isin(["y", "n", "yes", "no", "approved", "rejected", "1", "0"])]
df["Loan_Status"] = df["Loan_Status"].replace({
    "y": 1, "yes": 1, "approved": 1, "1": 1,
    "n": 0, "no": 0, "rejected": 0, "0": 0
})
df["Loan_Status"] = df["Loan_Status"].astype(int)

print("\nAfter cleaning target:")
print(df["Loan_Status"].value_counts())

# ======================
# 3. SPLIT FEATURES & TARGET
# ======================
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# ======================
# 4. ENCODE CATEGORICAL FEATURES
# ======================
label_encoders = {}
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# ======================
# 5. CHECK DATA VALIDITY
# ======================
print("\nDataset shape:", X.shape)
if len(y.unique()) < 2:
    raise ValueError("Only one class found in target!")

# ======================
# 6. TRAIN TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ======================
# 7. APPLY SMOTE ONLY ON TRAIN DATA
# ======================
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train).value_counts())

# ======================
# 8. SCALING
# ======================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ======================
# 9. MODEL TRAINING
# ======================
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ======================
# 10. PREDICTIONS
# ======================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ======================
# 11. EVALUATION
# ======================
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nROC AUC:", roc_auc_score(y_test, y_prob))

# ======================
# 12. SAVE MODEL (next to this script)
# ======================
joblib.dump(model,              os.path.join(BASE_DIR, "loan_model.pkl"))
joblib.dump(scaler,             os.path.join(BASE_DIR, "scaler.pkl"))
joblib.dump(X.columns.tolist(), os.path.join(BASE_DIR, "columns.pkl"))
joblib.dump(label_encoders,     os.path.join(BASE_DIR, "label_encoders.pkl"))

print("\n✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
print(f"✅ Model files saved to: {BASE_DIR}")
