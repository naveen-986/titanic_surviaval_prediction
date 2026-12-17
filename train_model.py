
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

df = pd.read_csv("data/train.csv")

print("Dataset Loaded:", df.shape)

# --------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------

df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")

df["Title"] = df["Title"].replace({
    "Lady": "Rare",
    "Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
    "Jonkheer": "Rare",
    "Dona": "Rare",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# --------------------------------
# 3. SELECT FEATURES
# --------------------------------

features = [
    "Pclass",
    "Sex",
    "Age",
    "Embarked",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "Title"
]

X = df[features]
y = df["Survived"]

numerical_features = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone"
]

categorical_features = [
    "Sex",
    "Embarked",
    "Title"
]

# --------------------------------
# 4. PREPROCESSING
# --------------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# --------------------------------
# 5. FINAL MODEL
# --------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        C=10,
        max_iter=2000,
        solver="lbfgs"
    ))
])

# --------------------------------
# 6. TRAIN-TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------
# 7. TRAIN MODEL
# --------------------------------

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# --------------------------------
# 8. EVALUATION
# --------------------------------

print("\n========== FINAL MODEL RESULTS ==========")

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------
# 9. SAVE MODEL
# --------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/titanic_model.pkl")

print("\nFinal Model Saved Successfully!")
