import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("Loading datasets...")

dataset_path = "dataset"

# ---------------------------
# Load datasets
# ---------------------------

gh = pd.read_csv(os.path.join(dataset_path, "ghprdata.csv"))
jm1 = pd.read_csv(os.path.join(dataset_path, "jm1.csv"))
cm1 = pd.read_csv(os.path.join(dataset_path, "cm1.csv"))

print("GitHub rows:", len(gh))
print("JM1 rows:", len(jm1))
print("CM1 rows:", len(cm1))

# ======================================================
# 1️⃣ GitHub Dataset Feature Extraction
# ======================================================

print("\nProcessing GitHub dataset...")

commit_col = gh.columns[7]
diff_col = gh.columns[6]
path_col = gh.columns[14]

gh[commit_col] = gh[commit_col].fillna("").astype(str)
gh[diff_col] = gh[diff_col].fillna("").astype(str)
gh[path_col] = gh[path_col].fillna("").astype(str)

gh_features = pd.DataFrame()

gh_features["commit_length"] = gh[commit_col].apply(len)
gh_features["diff_size"] = gh[diff_col].apply(len)
gh_features["path_depth"] = gh[path_col].apply(lambda x: x.count("/"))

gh_features["has_fix"] = gh[commit_col].str.contains("fix", case=False).astype(int)
gh_features["has_bug"] = gh[commit_col].str.contains("bug", case=False).astype(int)
gh_features["has_error"] = gh[commit_col].str.contains("error", case=False).astype(int)

gh_features["lines_added"] = gh[diff_col].apply(lambda x: x.count("+"))
gh_features["lines_removed"] = gh[diff_col].apply(lambda x: x.count("-"))

gh["bug"] = gh[commit_col].str.contains(
    "fix|bug|error|patch|issue|defect", case=False
).astype(int)

# ======================================================
# 2️⃣ PROMISE Dataset Feature Extraction
# ======================================================

print("Processing JM1 + CM1 datasets...")

promise = pd.concat([jm1, cm1], ignore_index=True)

promise.columns = [c.lower() for c in promise.columns]

# normalize target
if "defects" in promise.columns:
    promise["bug"] = (promise["defects"] > 0).astype(int)
elif "bug" in promise.columns:
    promise["bug"] = promise["bug"].astype(int)

# numeric features only
promise_features = promise.select_dtypes(include=[np.number]).drop(columns=["bug"], errors="ignore")

# normalize column names to match GitHub features
promise_features = promise_features.iloc[:, :8]

promise_features.columns = [
    "commit_length",
    "diff_size",
    "path_depth",
    "has_fix",
    "has_bug",
    "has_error",
    "lines_added",
    "lines_removed"
]
FEATURE_COLUMNS = [
    "commit_length",
    "diff_size",
    "path_depth",
    "has_fix",
    "has_bug",
    "has_error",
    "lines_added",
    "lines_removed"
]

X = X[FEATURE_COLUMNS]
# ======================================================
# 3️⃣ Combine datasets
# ======================================================

X = pd.concat([gh_features, promise_features], ignore_index=True)

y = pd.concat([
    gh["bug"],
    promise["bug"]
], ignore_index=True)

print("\nTotal training samples:", len(X))

print("Class distribution:")
print(y.value_counts())

# ======================================================
# 4️⃣ Train/Test Split
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ======================================================
# 5️⃣ Scaling
# ======================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

# ======================================================
# 6️⃣ Train Model
# ======================================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    random_state=42
)

model.fit(X_train, y_train)

# ======================================================
# 7️⃣ Evaluation
# ======================================================

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred)
rec = recall_score(y_test, pred)
f1 = f1_score(y_test, pred)

print("\nModel Performance")
print("-------------------------")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
print("F1 Score :", f1)

# ======================================================
# 8️⃣ Save Model
# ======================================================

joblib.dump(model, "risk_model.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")
joblib.dump(FEATURE_COLUMNS, "feature_columns.pkl")
print("\nModel saved as risk_model.pkl")
print("Feature list saved as feature_columns.pkl")