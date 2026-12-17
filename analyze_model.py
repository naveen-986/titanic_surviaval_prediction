
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load dataset and trained model
df = pd.read_csv("data/train.csv")
model = joblib.load("models/titanic_model.pkl")

# Same feature engineering as training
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

features = [
    "Pclass", "Sex", "Age", "Embarked", "SibSp",
    "Parch", "Fare", "FamilySize", "IsAlone", "Title"
]

X = df[features]
y = df["Survived"]

# Same train-test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Predictions
y_pred = model.predict(X_test)

# --------------------------------
# 1. FEATURE IMPORTANCE
# --------------------------------

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
coefficients = classifier.coef_[0]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Importance": np.abs(coefficients)
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\n========== TOP 15 FEATURE IMPORTANCE ==========")
print(importance_df.head(15).to_string(index=False))

# Plot feature importance
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Absolute Coefficient")
plt.ylabel("Features")
plt.title("Top 15 Feature Importance - Logistic Regression")
plt.tight_layout()

plt.savefig("models/feature_importance.png")
plt.show()

# --------------------------------
# 2. ERROR ANALYSIS
# --------------------------------

error_df = X_test.copy()

error_df.insert(
    0, "PassengerId",
    df.loc[X_test.index, "PassengerId"]
)

error_df["Actual"] = y_test
error_df["Predicted"] = y_pred

# Keep only incorrectly predicted passengers
errors = error_df[
    error_df["Actual"] != error_df["Predicted"]
].copy()

errors["Actual"] = errors["Actual"].map({
    0: "Did Not Survive",
    1: "Survived"
})

errors["Predicted"] = errors["Predicted"].map({
    0: "Did Not Survive",
    1: "Survived"
})

print("\n========== MISCLASSIFIED PASSENGERS ==========")
print(errors.to_string(index=False))

# False Positive and False Negative counts
cm = confusion_matrix(y_test, y_pred)

print("\n========== ERROR SUMMARY ==========")
print("False Positives:", cm[0][1])
print("False Negatives:", cm[1][0])
print("Total Errors:", len(errors))

# Save error analysis
errors.to_csv("models/error_analysis.csv", index=False)

print("\nFeature importance chart saved!")
print("Error analysis CSV saved!")
