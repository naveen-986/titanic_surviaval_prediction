
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/train.csv")

# Feature Engineering
df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")
df["Title"] = df["Title"].replace({
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare",
    "Col": "Rare", "Don": "Rare", "Dr": "Rare",
    "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
    "Jonkheer": "Rare", "Dona": "Rare",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"
})

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["IsChild"] = ((df["Age"] < 16) & df["Age"].notna()).astype(int)
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
df["AgeMissing"] = df["Age"].isna().astype(int)

base_features = [
    "Pclass", "Sex", "Age", "Embarked", "SibSp",
    "Parch", "Fare", "FamilySize", "IsAlone", "Title"
]

feature_sets = {
    "Original 10 Features": base_features,
    "Original + IsChild": base_features + ["IsChild"],
    "Original + FarePerPerson": base_features + ["FarePerPerson"],
    "Original + AgeMissing": base_features + ["AgeMissing"],
    "Original + All 3": base_features + [
        "IsChild", "FarePerPerson", "AgeMissing"
    ]
}

y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

results = []

for name, features in feature_sets.items():

    numerical_features = [
        f for f in features
        if f in [
            "Pclass", "Age", "SibSp", "Parch", "Fare",
            "FamilySize", "IsAlone", "IsChild",
            "FarePerPerson", "AgeMissing"
        ]
    ]

    categorical_features = [
        f for f in features
        if f in ["Sex", "Embarked", "Title"]
    ]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numerical_features),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=10, max_iter=2000
        ))
    ])

    scores = cross_val_score(
        model,
        X_train[features],
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    results.append({
        "Feature Set": name,
        "Mean F1": scores.mean(),
        "Std": scores.std()
    })

results_df = pd.DataFrame(results).sort_values(
    "Mean F1", ascending=False
)

print("\n========== FEATURE ABLATION RESULTS ==========")
print(results_df.to_string(index=False))
