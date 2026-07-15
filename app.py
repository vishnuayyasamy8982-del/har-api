from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained model
model = joblib.load("har_model.pkl")

activities = {
    0: "Standing",
    1: "Sitting",
    2: "Laying",
    3: "Walking",
    4: "Running"
}


def extract_features(df):

    # Remove time columns
    sensor_data = df.iloc[:, [1, 2, 3, 5, 6, 7]]

    features = []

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

    return np.array(features).reshape(1, -1)


@app.route("/")
def home():
    return "HAR API Running Successfully!"


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No CSV uploaded"}), 400

    file = request.files["file"]

    df = pd.read_csv(file, header=None)

    features = extract_features(df)

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]
    confidence = round(float(np.max(probabilities)) * 100, 2)

    return jsonify({
        "activity": activities[int(prediction)],
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
