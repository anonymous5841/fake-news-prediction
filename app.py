from flask import Flask, request, render_template, jsonify
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Trained_Models")

# --- Load Trained Model ---
print("Loading naive_bayes_model.pkl ...")
model = joblib.load(os.path.join(MODEL_DIR, "naive_bayes_model.pkl"))
print("Model loaded successfully!")

# --- Load vectorizer ---
print("Loading tfidf_vectorizer.pkl ...")
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
print("Vectorizer loaded successfully!")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        news = request.form.get("news")

        # Validation
        if not news:
            return jsonify({"error": "No text provided"}), 400

        
        #Apply TF-IDF vectorization
        text_vectorized = vectorizer.transform([news])

        # Make prediction
        prediction = model.predict(text_vectorized)[0]

        result = "Fake News" if prediction == 0 else "Real News"

        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))