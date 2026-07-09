# Iris Flower Classification
# Machine Learning Project using Scikit-learn

# Import required libraries
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------
# 1. Load Iris Dataset
# ---------------------------------------------------

iris = load_iris()

# Features (measurements)
X = iris.data

# Labels (species)
y = iris.target

print("Feature Names:")
print(iris.feature_names)

print("\nFlower Classes:")
print(iris.target_names)


# ---------------------------------------------------
# 2. Split Dataset into Training and Testing Data
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data size:", X_train.shape)
print("Testing data size:", X_test.shape)


# ---------------------------------------------------
# 3. Feature Scaling
# ---------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


# ---------------------------------------------------
# 4. Create Machine Learning Model
# ---------------------------------------------------

model = KNeighborsClassifier(
    n_neighbors=3
)


# ---------------------------------------------------
# 5. Train Model
# ---------------------------------------------------

model.fit(
    X_train,
    y_train
)

print("\nModel Training Completed")


# ---------------------------------------------------
# 6. Make Predictions
# ---------------------------------------------------

y_pred = model.predict(X_test)


# ---------------------------------------------------
# 7. Evaluate Model Performance
# ---------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nModel Accuracy:")
print(accuracy)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)


# ---------------------------------------------------
# 8. Confusion Matrix Visualization
# ---------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris Flower Classification")

plt.show()


# ---------------------------------------------------
# 9. Test New Flower Data
# ---------------------------------------------------

# Example measurements:
# sepal length, sepal width, petal length, petal width

new_flower = [
    [5.1, 3.5, 1.4, 0.2]
]


# Scale input data
new_flower = scaler.transform(
    new_flower
)


# Prediction
prediction = model.predict(
    new_flower
)


print("\nPredicted Flower Species:")
print(
    iris.target_names[prediction][0]
)