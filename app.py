import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the pickled Keras Sequential model safely
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ANN_Ex.pkl")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "ANN_Ex")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Exact 10 input columns matching model input shape (None, 10)
INPUT_COLUMNS = [
    {"name": "income", "label": "Income", "placeholder": "e.g. 45.50"},
    {"name": "limit", "label": "Limit", "placeholder": "e.g. 6000"},
    {"name": "rating", "label": "Rating", "placeholder": "e.g. 420"},
    {"name": "cards", "label": "Cards", "placeholder": "e.g. 3"},
    {"name": "age", "label": "Age", "placeholder": "e.g. 34"},
    {"name": "education", "label": "Education", "placeholder": "e.g. 14"},
    {"name": "gender", "label": "Gender", "placeholder": "e.g. 0 or 1"},
    {"name": "student", "label": "Student", "placeholder": "e.g. 0 or 1"},
    {"name": "married", "label": "Married", "placeholder": "e.g. 0 or 1"},
    {"name": "ethnicity", "label": "Ethnicity", "placeholder": "e.g. 0, 1, or 2"},
]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Credit Balance Predictor | ANN Dashboard</title>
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
            background: linear-gradient(135deg, #0f172a, #1e1b4b, #312e81, #0f766e);
            background-size: 300% 300%;
            animation: gradientFlow 14s ease infinite;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 32px 16px;
            color: #ffffff;
        }
        @keyframes gradientFlow {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        .dashboard-wrapper {
            width: 100%;
            max-width: 940px;
            background: rgba(255, 255, 255, 0.11);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border-radius: 26px;
            border: 1px solid rgba(255, 255, 255, 0.24);
            box-shadow: 0 28px 60px rgba(0, 0, 0, 0.5);
            padding: 40px;
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
        }
        .header h1 {
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #a78bfa, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header p {
            color: #e2e8f0;
            font-size: 0.95rem;
            margin-top: 6px;
        }
        .meta-pills {
            display: flex;
            justify-content: center;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 12px;
        }
        .pill {
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #bae6fd;
        }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 18px;
        }
        .input-box {
            display: flex;
            flex-direction: column;
        }
        .input-box label {
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 6px;
            color: #f8fafc;
        }
        .input-box input {
            padding: 12px 15px;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.28);
            background: rgba(15, 23, 42, 0.48);
            color: #ffffff;
            font-size: 0.95rem;
            outline: none;
            transition: all 0.25s ease;
        }
        .input-box input::placeholder {
            color: rgba(255, 255, 255, 0.42);
        }
        .input-box input:focus {
            border-color: #38bdf8;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.55);
            background: rgba(15, 23, 42, 0.75);
        }
        .btn-group {
            margin-top: 30px;
            display: flex;
            justify-content: center;
            gap: 15px;
            flex-wrap: wrap;
        }
        .btn-predict {
            padding: 14px 38px;
            border: none;
            border-radius: 14px;
            font-size: 1rem;
            font-weight: 600;
            color: #ffffff;
            cursor: pointer;
            background: linear-gradient(135deg, #6366f1, #06b6d4);
            box-shadow: 0 10px 25px rgba(99, 102, 241, 0.45);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .btn-predict:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 32px rgba(6, 182, 212, 0.6);
        }
        .btn-reset {
            padding: 14px 26px;
            border-radius: 14px;
            font-size: 0.95rem;
            font-weight: 600;
            color: #e2e8f0;
            text-decoration: none;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.24);
            transition: background 0.2s ease;
        }
        .btn-reset:hover {
            background: rgba(255, 255, 255, 0.22);
        }
        .balance-banner {
            margin-top: 30px;
            padding: 26px;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.28), rgba(99, 102, 241, 0.28));
            border: 1px solid rgba(52, 211, 153, 0.6);
            text-align: center;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.35);
        }
        .balance-banner span {
            font-size: 0.88rem;
            letter-spacing: 1.8px;
            text-transform: uppercase;
            color: #a7f3d0;
        }
        .balance-banner h2 {
            font-size: 2.5rem;
            font-weight: 700;
            margin-top: 8px;
            color: #ffffff;
        }
        .error-banner {
            margin-top: 24px;
            padding: 16px;
            border-radius: 14px;
            background: rgba(239, 68, 68, 0.25);
            border: 1px solid rgba(248, 113, 113, 0.65);
            color: #fecaca;
            text-align: center;
            font-size: 0.92rem;
        }
    </style>
</head>
<body>
    <div class="dashboard-wrapper">
        <div class="header">
            <h1>Credit Balance Prediction</h1>
            <p>Enter values for Income, Limit, Rating, Cards, Age, Education, Gender, Student, Married, and Ethnicity</p>
            <div class="meta-pills">
                <span class="pill">Model: ANN_Ex (Keras Sequential)</span>
                <span class="pill">Inputs: 10 Columns</span>
                <span class="pill">Target Output: Balance</span>
            </div>
        </div>

        <form method="POST" action="/">
            <div class="form-grid">
                {% for col in input_columns %}
                <div class="input-box">
                    <label for="{{ col.name }}">{{ col.label }}</label>
                    <input
                        type="number"
                        step="any"
                        id="{{ col.name }}"
                        name="{{ col.name }}"
                        placeholder="{{ col.placeholder }}"
                        value="{{ values.get(col.name, '') }}"
                        required
                    >
                </div>
                {% endfor %}
            </div>

            <div class="btn-group">
                <button type="submit" class="btn-predict">Predict Balance</button>
                <a href="/" class="btn-reset">Clear</a>
            </div>
        </form>

        {% if balance is not none %}
        <div class="balance-banner">
            <span>Predicted Balance</span>
            <h2>{{ balance }}</h2>
        </div>
        {% endif %}

        {% if error %}
        <div class="error-banner">
            {{ error }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    balance = None
    error = None
    values = {}

    if request.method == "POST":
        try:
            row = []
            for col in INPUT_COLUMNS:
                raw_val = request.form.get(col["name"], "").strip()
                values[col["name"]] = raw_val
                row.append(float(raw_val))

            features_arr = np.array([row], dtype=np.float32)
            pred = model.predict(features_arr, verbose=0)
            balance = f"{float(pred[0][0]):,.2f}"
        except Exception as exc:
            error = f"Prediction Error: {str(exc)}"

    return render_template_string(
        HTML_TEMPLATE,
        input_columns=INPUT_COLUMNS,
        values=values,
        balance=balance,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
