import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# ==============================================================================
# 1. EXACT 10 INPUT COLUMNS & TARGET NAME
# ==============================================================================
FEATURE_NAMES = [
    "Income",
    "Limit",
    "Rating",
    "Cards",
    "Age",
    "Education",
    "Gender",
    "Student",
    "Married",
    "Ethnicity",
]
TARGET_NAME = "Balance"

# ==============================================================================
# 2. LOAD THE KERAS PICKLE MODEL SAFELY
# ==============================================================================
MODEL_CANDIDATES = ["ANN_Ex.pkl", "ANN_Ex", "ANN_Ex.pickle"]
model = None
model_load_error = None

for filename in MODEL_CANDIDATES:
    if os.path.exists(filename):
        try:
            with open(filename, "rb") as f:
                model = pickle.load(f)
            break
        except Exception as e:
            model_load_error = f"Error loading '{filename}': {str(e)}"

if model is None and model_load_error is None:
    model_load_error = (
        "Model file not found. Place 'ANN_Ex.pkl' (or 'ANN_Ex') in the same "
        "directory as app.py."
    )

# ==============================================================================
# 3. EMBEDDED HTML & CSS TEMPLATE
# ==============================================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ target_name }} Predictor — ANN_Ex Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 45%, #311042 100%);
            --card-bg: rgba(255, 255, 255, 0.08);
            --card-border: rgba(255, 255, 255, 0.16);
            --accent-primary: #38bdf8;
            --accent-secondary: #a855f7;
            --text-main: #f8fafc;
            --text-muted: #cbd5e1;
            --input-bg: rgba(15, 23, 42, 0.65);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background: var(--bg-gradient);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem 1rem;
            position: relative;
            overflow-x: hidden;
        }

        body::before, body::after {
            content: '';
            position: fixed;
            width: 420px;
            height: 420px;
            border-radius: 50%;
            filter: blur(110px);
            z-index: 0;
            opacity: 0.45;
            pointer-events: none;
        }

        body::before {
            background: #38bdf8;
            top: -100px;
            left: -100px;
        }

        body::after {
            background: #c026d3;
            bottom: -120px;
            right: -100px;
        }

        .container {
            position: relative;
            z-index: 1;
            width: 100%;
            max-width: 960px;
            background: var(--card-bg);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--card-border);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 25px 60px -15px rgba(0, 0, 0, 0.65),
                        0 0 40px rgba(168, 85, 247, 0.15);
        }

        .header {
            text-align: center;
            margin-bottom: 2.2rem;
        }

        .badge {
            display: inline-block;
            padding: 0.35rem 1rem;
            border-radius: 999px;
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.2), rgba(168, 85, 247, 0.2));
            border: 1px solid rgba(56, 189, 248, 0.4);
            color: #7dd3fc;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.85rem;
        }

        h1 {
            font-family: 'Outfit', sans-serif;
            font-size: 2.3rem;
            font-weight: 800;
            background: linear-gradient(to right, #ffffff, #38bdf8, #e879f9);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.02em;
            margin-bottom: 0.5rem;
        }

        .subtitle {
            color: var(--text-muted);
            font-size: 0.98rem;
        }

        .alert-error {
            background: rgba(239, 68, 68, 0.18);
            border: 1px solid rgba(248, 113, 113, 0.5);
            color: #fecaca;
            padding: 1rem 1.25rem;
            border-radius: 14px;
            margin-bottom: 1.75rem;
            font-size: 0.92rem;
            box-shadow: 0 10px 25px rgba(239, 68, 68, 0.15);
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1.25rem 1.5rem;
        }

        @media (max-width: 680px) {
            .form-grid {
                grid-template-columns: 1fr;
            }
            .container {
                padding: 1.75rem 1.25rem;
            }
            h1 {
                font-size: 1.85rem;
            }
        }

        .input-group {
            display: flex;
            flex-direction: column;
        }

        label {
            font-size: 0.9rem;
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 0.45rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        label span.index-tag {
            font-size: 0.72rem;
            color: #94a3b8;
            background: rgba(255, 255, 255, 0.06);
            padding: 0.12rem 0.5rem;
            border-radius: 6px;
        }

        input[type="number"] {
            width: 100%;
            padding: 0.85rem 1rem;
            background: var(--input-bg);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            color: #ffffff;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.96rem;
            transition: all 0.25s ease;
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.25);
        }

        input[type="number"]:focus {
            outline: none;
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.25),
                        inset 0 2px 4px rgba(0, 0, 0, 0.25);
            background: rgba(15, 23, 42, 0.85);
        }

        input[type="number"]::placeholder {
            color: #64748b;
        }

        .actions {
            margin-top: 2rem;
            display: flex;
            gap: 1rem;
        }

        .btn-predict {
            flex: 1;
            padding: 1rem 1.75rem;
            border: none;
            border-radius: 14px;
            background: linear-gradient(135deg, #0ea5e9 0%, #8b5cf6 50%, #d946ef 100%);
            background-size: 200% auto;
            color: #ffffff;
            font-family: 'Outfit', sans-serif;
            font-size: 1.08rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 12px 28px -6px rgba(139, 92, 246, 0.55);
        }

        .btn-predict:hover {
            background-position: right center;
            transform: translateY(-2px);
            box-shadow: 0 16px 34px -6px rgba(217, 70, 239, 0.65);
        }

        .btn-reset {
            padding: 1rem 1.4rem;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            background: rgba(255, 255, 255, 0.06);
            color: #e2e8f0;
            font-family: 'Outfit', sans-serif;
            font-size: 0.98rem;
            font-weight: 600;
            text-decoration: none;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            transition: all 0.25s ease;
        }

        .btn-reset:hover {
            background: rgba(255, 255, 255, 0.14);
            color: #ffffff;
        }

        .result-dashboard {
            margin-top: 2.25rem;
            padding: 2rem;
            border-radius: 20px;
            background: linear-gradient(145deg, rgba(16, 185, 129, 0.14), rgba(56, 189, 248, 0.14));
            border: 1px solid rgba(52, 211, 153, 0.4);
            box-shadow: 0 20px 45px -12px rgba(16, 185, 129, 0.3);
            animation: slideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1);
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(16px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            padding-bottom: 1.25rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        }

        .result-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #6ee7b7;
            font-weight: 700;
        }

        .result-value {
            font-family: 'Outfit', sans-serif;
            font-size: 2.6rem;
            font-weight: 800;
            color: #ffffff;
            text-shadow: 0 4px 20px rgba(16, 185, 129, 0.45);
        }

        .arch-pill {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.14);
            padding: 0.5rem 0.9rem;
            border-radius: 12px;
            font-size: 0.8rem;
            color: #cbd5e1;
        }

        .summary-grid {
            margin-top: 1.25rem;
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
            gap: 0.75rem;
        }

        .summary-item {
            background: rgba(15, 23, 42, 0.5);
            padding: 0.65rem 0.85rem;
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .summary-item small {
            display: block;
            color: #94a3b8;
            font-size: 0.74rem;
            margin-bottom: 0.2rem;
        }

        .summary-item strong {
            color: #f1f5f9;
            font-size: 0.92rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="badge">ANN_Ex &bull; Keras 3 Neural Model</div>
            <h1>{{ target_name }} Prediction Studio</h1>
            <p class="subtitle">Enter numeric values for Income, Limit, Rating, Cards, Age, Education, Gender, Student, Married, and Ethnicity</p>
        </div>

        {% if error %}
        <div class="alert-error">
            <strong>Notice:</strong> {{ error }}
        </div>
        {% endif %}

        <form method="POST" action="/">
            <div class="form-grid">
                {% for name in feature_names %}
                {% set i = loop.index0 %}
                <div class="input-group">
                    <label for="{{ name }}">
                        <span>{{ name }}</span>
                        <span class="index-tag">Col {{ i + 1 }}</span>
                    </label>
                    <input
                        type="number"
                        step="any"
                        id="{{ name }}"
                        name="{{ name }}"
                        placeholder="Enter {{ name }}"
                        value="{{ values[i] if values else '' }}"
                        required
                    >
                </div>
                {% endfor %}
            </div>

            <div class="actions">
                <button type="submit" class="btn-predict">Predict {{ target_name }}</button>
                <a href="/" class="btn-reset">Clear</a>
            </div>
        </form>

        {% if prediction is not none %}
        <div class="result-dashboard">
            <div class="result-header">
                <div>
                    <div class="result-label">Predicted {{ target_name }}</div>
                    <div class="result-value">{{ "%.4f"|format(prediction) }}</div>
                </div>
                <div class="arch-pill">
                    Topology: 10 &rarr; 8 &rarr; 10 &rarr; 20 &rarr; 1 (Linear)
                </div>
            </div>

            <div class="summary-grid">
                {% for name in feature_names %}
                {% set i = loop.index0 %}
                <div class="summary-item">
                    <small>{{ name }}</small>
                    <strong>{{ values[i] }}</strong>
                </div>
                {% endfor %}
            </div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

# ==============================================================================
# 4. ROUTES
# ==============================================================================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = model_load_error
    submitted_values = []

    if request.method == "POST":
        if model is None:
            error = model_load_error or "Model is not loaded."
        else:
            try:
                numeric_inputs = []
                for name in FEATURE_NAMES:
                    raw_val = request.form.get(name, "").strip()
                    submitted_values.append(raw_val)
                    numeric_inputs.append(float(raw_val))

                input_array = np.array([numeric_inputs], dtype=np.float32)
                raw_pred = model.predict(input_array, verbose=0)
                prediction = float(np.squeeze(raw_pred))
            except ValueError:
                error = "Please enter valid numeric values for all 10 input fields."
            except Exception as e:
                error = f"Prediction error: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        feature_names=FEATURE_NAMES,
        target_name=TARGET_NAME,
        prediction=prediction,
        values=submitted_values,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
