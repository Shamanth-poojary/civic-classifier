import os
import re
import string
import pickle
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Paths for the models
MODEL_PATH = os.path.join("models", "model.pkl")
VECTORIZER_PATH = os.path.join("models", "vectorizer.pkl")

# Global variables for model and vectorizer
model = None
vectorizer = None

def clean_text(text):
    """
    Cleans complaint text in the exact same way as during training.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_models():
    global model, vectorizer
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return False
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)
        print("Models loaded successfully.")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

@app.route("/")
def home():
   
    models_ready = True
    if model is None or vectorizer is None:
        models_ready = load_models()
    return render_template("index.html", models_ready=models_ready)

@app.route("/predict", methods=["POST"])
def predict():
    global model, vectorizer
    if model is None or vectorizer is None:
        if not load_models():
            return jsonify({"error": "Model files are missing. Please train the model first by running train_model.py."}), 500
            
  
    data = request.get_json()
    if not data or "complaint" not in data:
        return jsonify({"error": "No complaint description provided."}), 400
        
    complaint_text = data["complaint"]
    if not complaint_text.strip():
        return jsonify({"error": "Complaint text cannot be empty."}), 400
        
    # Preprocess
    cleaned_complaint = clean_text(complaint_text)
    
    # Vectorize
    vectorized_text = vectorizer.transform([cleaned_complaint])
    
    # Predict
    predicted_dept = model.predict(vectorized_text)[0]
    
   
    probabilities = model.predict_proba(vectorized_text)[0]
    class_labels = model.classes_
    
  
    confidence_scores = {
        label: float(prob) for label, prob in zip(class_labels, probabilities)
    }
   
    sorted_confidence = dict(sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True))
    
    # Primary confidence score
    primary_confidence = confidence_scores[predicted_dept]
    
    return jsonify({
        "status": "success",
        "complaint": complaint_text,
        "clean_complaint": cleaned_complaint,
        "prediction": predicted_dept,
        "confidence": primary_confidence,
        "all_probabilities": sorted_confidence
    })

if __name__ == "__main__":
    # Ensure models are loaded on startup
    load_models()
    # Start the server on port 5000
    app.run(debug=True, host="0.0.0.0", port=5000)
