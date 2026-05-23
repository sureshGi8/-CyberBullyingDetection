# -*- coding: utf-8 -*-
"""
CyberBullying Detection - Flask Web Application
"""

from flask import Flask, request, jsonify, render_template
import joblib
import re
import os

app = Flask(__name__)

# ─── Load models at startup ───────────────────────────────────────────────────
print("Loading models...")
vectorizer = joblib.load('vectorizer.joblib')
model      = joblib.load('svm_model.joblib')   # change to lr_model.joblib if preferred
print("Models loaded successfully.")

# ─── Text preprocessing ───────────────────────────────────────────────────────
def clean_text(text):
    """Basic cleaning: lowercase and remove non-alphabetic characters."""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON: { "comment": "your text here" }
    Returns JSON: { "Classification": "Cyberbullying" | "Not Cyberbullying" }
    """
    data = request.get_json(force=True, silent=True)

    if not data or 'comment' not in data:
        return jsonify({'error': 'Please provide a comment in JSON format.'}), 400

    comment = data['comment'].strip()

    if not comment:
        return jsonify({'error': 'Comment cannot be empty.'}), 400

    # Preprocess → vectorize → predict
    cleaned    = clean_text(comment)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    label = 'Cyberbullying' if prediction == 1 else 'Not Cyberbullying'

    return jsonify({'Classification': label})


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
