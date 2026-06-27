import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
df = pd.read_csv("Titanic-Dataset.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

# -----------------------------
# Check Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Features and Target
# -----------------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

# -----------------------------
# Numerical and Categorical Columns
# -----------------------------
numerical_features = ["Age", "Fare", "SibSp", "Parch", "Pclass"]

categorical_features = ["Sex", "Embarked"]
# -----------------------------
# Numerical Pipeline
# -----------------------------
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# -----------------------------
# Categorical Pipeline
# -----------------------------
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# -----------------------------
# Preprocessor
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

# -----------------------------
# Machine Learning Pipeline
# -----------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# -----------------------------
# Train Model
# -----------------------------
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# -----------------------------
# Make Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Model Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "model.pkl")

print("\nModel saved as model.pkl")

# -----------------------------
# Save Metrics
# -----------------------------
with open("metrics.txt", "w") as file:
    file.write(f"Accuracy: {accuracy:.2f}\n\n")
    file.write(classification_report(y_test, y_pred))

print("Metrics saved as metrics.txt")