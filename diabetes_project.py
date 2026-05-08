import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("diabetes.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

print("\nZero values before cleaning:")
for col in cols:
    print(col, ":", (df[col] == 0).sum())

for col in cols:
    df[col] = df[col].replace(0, df[col].median())

print("\nZero values after cleaning:")
for col in cols:
    print(col, ":", (df[col] == 0).sum())

print("\nStatistics:")
print(df.describe())

# Step 3
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())
from sklearn.model_selection import train_test_split

# Step 4: Split data

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)

print("\nDataset Split:")
print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_val shape:", y_val.shape)
print("y_test shape:", y_test.shape)
# Step 5: Model Selection

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

print("\nSelected Models:")
for name in models.keys():
    print(name)


# Step 6: Model Training

print("\nModel Training Started...")

for name, model in models.items():
    model.fit(X_train, y_train)
    print(name, "trained successfully")

print("\nAll models trained successfully!")
# Step 7: Performance Evaluation

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

results = []

print("\nPerformance Evaluation:")

for name, model in models.items():
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    # Step 8: Performance Comparison

results_df = pd.DataFrame(results)

print("\nComparison Table:")
print(results_df)
# Step 9: Visualization

import matplotlib.pyplot as plt
import seaborn as sns

# Accuracy graph
plt.figure(figsize=(8, 5))
sns.barplot(x="Model", y="Accuracy", data=results_df)
plt.title("Model Accuracy Comparison")
plt.show()

# F1 Score graph
plt.figure(figsize=(8, 5))
sns.barplot(x="Model", y="F1 Score", data=results_df)
plt.title("Model F1 Score Comparison")
plt.show()
# Validation Set Evaluation

print("\nValidation Set Results:")

for name, model in models.items():
    y_val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_val_pred)

    print(name, "Validation Accuracy:", val_accuracy)