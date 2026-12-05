import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the pickled Keras Sequential model safely
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ANN_Ex.pkl")
if not os.path.exists(MODEL_PATH):
    # Fallback if the file was saved without the .pkl extension
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "ANN_Ex")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Define the 10 input features matching input_layer_2 shape (None, 10)
# You can rename the labels/placeholders below to match your exact dataset columns!
FEATURES = [
    {"name": "f1", "label": "Feature 1", "placeholder": "e.g. 0.50"},
    {"name": "f2", "label": "Feature 2", "placeholder": "e.g. 12.4"},
    {"name": "f3", "label": "Feature 3", "placeholder": "e.g. 3.20"},
    {"name": "f4", "label": "Feature 4", "placeholder": "e.g. 1.00"},
    {"name": "f5", "label": "Feature 5", "placeholder": "e.g. 45.0"},
    {"name": "f6", "label": "Feature 6", "placeholder": "e.g. 0.85"},
    {"name": "f7", "label": "Feature 7", "placeholder": "e.g. 2.10"},
    {"name": "f8", "label": "Feature 8", "placeholder": "e.g. 6.75"},
    {"name": "f9", "label": "Feature 9", "placeholder": "e.g. 0.12"},
    {"name": "f10", "label": "Feature 10", "placeholder": "e.g. 9.30"},
]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ANN Regression Predictor</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Poppins', sans-serif;
        }
        body {
            min-height: 100vh;
            background: linear-gradient(135deg, #0f2027, #203a43, #2c5364, #6a11cb, #2575fc);
            background-size: 300% 300%;
            animation: gradientBG 12s ease infinite;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 30px 15px;
            color: #ffffff;
        }
        @keyframes gradientBG {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        .dashboard-card {
            width: 100%;
            max-width: 880px;
            background: rgba(255, 255, 255, 0.12);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border-radius: 24px;
            border: 1px solid rgba(255, 255, 255, 0.25);
            box-shadow: 0 25px 50px rgba(0, 0, 0, 0.45);
            padding: 40px;
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
        }
        .header h1 {
            font-size: 2.1rem;
            font-weight: 700;
            background: linear-gradient(90deg, #00f2fe, #4facfe, #f093fb);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: 0.5px;
        }
        .header p {
            color: #e0e7ff;
            font-size: 0.95rem;
            margin-top: 6px;
        }
        .arch-badge {
            display: inline-block;
            margin-top: 10px;
            padding: 5px 14px;
            font-size: 0.78rem;
            border-radius: 50px;
            background: rgba(255, 255, 255, 0.15);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #a5f3fc;
        }
        .grid-form {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 18px;
        }
        .input-group {
            display: flex;
            flex-direction: column;
        }
        .input-group label {
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 6px;
            color: #f1f5f9;
        }
        .input-group input {
            padding: 12px 15px;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.3);
            background: rgba(15, 23, 42, 0.45);
            color: #ffffff;
            font-size: 0.95rem;
            outline: none;
            transition: all 0.25s ease;
        }
        .input-group input::placeholder {
            color: rgba(255, 255, 255, 0.45);
        }
        .input-group input:focus {
            border-color: #38bdf8;
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.55);
            background: rgba(15, 23, 42, 0.7);
        }
        .btn-row {
            margin-top: 28px;
            display: flex;
            gap: 15px;
            justify-content: center;
            flex-wrap: wrap;
        }
        .btn-predict {
            padding: 14px 36px;
            border: none;
            border-radius: 14px;
            font-size: 1rem;
            font-weight: 600;
            color: #ffffff;
            cursor: pointer;
            background: linear-gradient(135deg, #00c6ff, #0072ff);
            box-shadow: 0 10px 25px rgba(0, 114, 255, 0.45);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .btn-predict:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 30px rgba(0, 198, 255, 0.65);
        }
        .btn-reset {
            padding: 14px 26px;
            border-radius: 14px;
            font-size: 0.95rem;
            font-weight: 600;
            color: #e2e8f0;
            text-decoration: none;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.25);
            transition: background 0.2s ease;
        }
        .btn-reset:hover {
            background: rgba(255, 255, 255, 0.22);
        }
        .result-box {
            margin-top: 30px;
            padding: 24px;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(59, 130, 246, 0.25));
            border: 1px solid rgba(52, 211, 153, 0.5);
            text-align: center;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.3);
        }
        .result-box span {
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: #a7f3d0;
        }
        .result-box h2 {
            font-size: 2.3rem;
            margin-top: 6px;
            color: #ffffff;
        }
        .error-box {
            margin-top: 25px;
            padding: 16px;
            border-radius: 14px;
            background: rgba(239, 68, 68, 0.25);
            border: 1px solid rgba(248, 113, 113, 0.6);
            color: #fecaca;
            text-align: center;
            font-size: 0.92rem;
        }
    </style>
</head>
<body>
    <div class="dashboard-card">
        <div class="header">
            <h1>Artificial Neural Network Dashboard</h1>
            <p>Enter the 10 numeric input features below to generate a real-time regression prediction</p>
            <div class="arch-badge">Keras Sequential ANN &bull; Layers: 10 &rarr; 8 &rarr; 10 &rarr; 20 &rarr; 1</div>
        </div>

        <form method="POST" action="/">
            <div class="grid-form">
                {% for feat in features %}
                <div class="input-group">
                    <label for="{{ feat.name }}">{{ feat.label }}</label>
                    <input
                        type="number"
                        step="any"
                        id="{{ feat.name }}"
                        name="{{ feat.name }}"
                        placeholder="{{ feat.placeholder }}"
                        value="{{ values.get(feat.name, '') }}"
                        required
                    >
                </div>
                {% endfor %}
            </div>

            <div class="btn-row">
                <button type="submit" class="btn-predict">Predict Output</button>
                <a href="/" class="btn-reset">Clear Inputs</a>
            </div>
        </form>

        {% if prediction is not none %}
        <div class="result-box">
            <span>Predicted Target Value</span>
            <h2>{{ prediction }}</h2>
        </div>
        {% endif %}

        {% if error %}
        <div class="error-box">
            {{ error }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    values = {}

    if request.method == "POST":
        try:
            input_list = []
            for feat in FEATURES:
                raw_val = request.form.get(feat["name"], "").strip()
                values[feat["name"]] = raw_val
                input_list.append(float(raw_val))

            # Shape must be (1, 10) with dtype float32 to match Keras InputLayer
            input_array = np.array([input_list], dtype=np.float32)
            raw_pred = model.predict(input_array, verbose=0)
            prediction = f"{float(raw_pred[0][0]):.4f}"
        except Exception as exc:
            error = f"Prediction Error: {str(exc)}"

    return render_template_string(
        HTML_TEMPLATE,
        features=FEATURES,
        values=values,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
