import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# -----------------------------
# 1. LOAD DATASET
# -----------------------------
print("Loading dataset...")
df = pd.read_csv("creditcard.csv")   # make sure dataset is present in folder

print("Dataset loaded!")
print(df.head())

# -----------------------------
# 2. SPLIT FEATURES AND LABELS
# -----------------------------
X = df.drop("Class", axis=1)
y = df["Class"]

# -----------------------------
# 3. TRAIN/TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# -----------------------------
# 4. SCALE FEATURES
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 5. TRAIN MODEL
# -----------------------------
print("Training Random Forest model...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 6. PREDICTIONS
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 7. METRICS
# -----------------------------
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
