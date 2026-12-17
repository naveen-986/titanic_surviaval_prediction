
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Load dataset
df = pd.read_csv("data/train.csv")

# --------------------------------
# FEATURE ENGINEERING
# --------------------------------

# Title extraction
df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")

df["Title"] = df["Title"].replace({
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare",
    "Col": "Rare", "Don": "Rare", "Dr": "Rare",
    "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
    "Jonkheer": "Rare", "Dona": "Rare",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"
})

# Family features
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# NEW FEATURE 1: IsChild
df["IsChild"] = (
    (df["Age"] < 16) & (df["Age"].notna())
).astype(int)

# NEW FEATURE 2: FarePerPerson
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

# NEW FEATURE 3: AgeMissing
df["AgeMissing"] = df["Age"].isna().astype(int)

# --------------------------------
# FEATURES
# --------------------------------

features = [
    "Pclass", "Sex", "Age", "Embarked",
    "SibSp", "Parch", "Fare",
    "FamilySize", "IsAlone", "Title",
    "IsChild", "FarePerPerson", "AgeMissing"
]

X = df[features]
y = df["Survived"]

numerical_features = [
    "Pclass", "Age", "SibSp", "Parch", "Fare",
    "FamilySize", "IsAlone", "IsChild",
    "FarePerPerson", "AgeMissing"
]

categorical_features = ["Sex", "Embarked", "Title"]

# --------------------------------
# PREPROCESSING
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
# MODELS
# --------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# 5-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1"
        },
        n_jobs=-1
    )

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "Accuracy Std": scores["test_accuracy"].std()
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score", ascending=False
)

print("\n========== VERSION 2: 5-FOLD CROSS VALIDATION ==========")
print(results_df.to_string(index=False))

print("\nFeature Engineering V2 comparison completed!")
