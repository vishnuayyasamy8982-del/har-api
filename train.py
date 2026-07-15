import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================
# Dataset Path
# ==========================
DATASET_PATH = r"C:\Users\Chandru\OneDrive\Pictures\HAR PROJECT\dataset"

# Activity labels
activities = {
    "0.Stand": 0,
    "1.Sit": 1,
    "5.Lay": 2,
    "11.Walk": 3,
    "14.Run": 4
}

X = []
y = []

# ==========================
# Read all CSV files
# ==========================
for activity, label in activities.items():

    folder_path = os.path.join(DATASET_PATH, activity)

    for file in os.listdir(folder_path):

        if file.endswith(".csv"):

            file_path = os.path.join(folder_path, file)

            df = pd.read_csv(file_path, header=None)
            # Remove the time columns (Column 0 and Column 4)
            sensor_data = df.iloc[:, [1, 2, 3, 5, 6, 7]]

            features = []

            # Extract statistical features
            for col in sensor_data.columns:

                values = sensor_data[col]

                mean = values.mean()
                std = values.std()
                minimum = values.min()
                maximum = values.max()
                median = values.median()
                variance = values.var()
                rms = np.sqrt(np.mean(np.square(values)))
                iqr = values.quantile(0.75) - values.quantile(0.25)

                features.extend([
                    mean,
                    std,
                    minimum,
                    maximum,
                    median,
                    variance,
                    rms,
                    iqr
                ])

            X.append(features)
            y.append(label)
# ==========================
# Convert to NumPy arrays
# ==========================
X = np.array(X)
y = np.array(y)

print("Dataset Shape:", X.shape)
print("Labels Shape:", y.shape)

# ==========================
# Split Dataset
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42

)

# ==========================
# Train Model
# ==========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", accuracy)

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

# ==========================
# Save Model
# ==========================
joblib.dump(model, "har_model.pkl")

print("\nModel saved successfully as har_model.pkl")
