from flask import Flask, request, jsonify, render_template
import pickle
import os

app = Flask(__name__, template_folder='templates')

# Load the trained model
model_path = 'spam_classifier_model.pkl'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' not found.")
try:
    with open(model_path, 'rb') as file:
        clf = pickle.load(file)
    print("Model loaded successfully!")
except Exception as e:
    raise Exception(f"Error loading model: {e}")

# Home route with debug print
@app.route('/')
def home():
    print("Home route accessed")
    return render_template('index.html', prediction_text="", spam_probability=0.0)

# ✅ Test route to debug
@app.route('/test')
def test():
    return "Test route is working!"

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        email = request.form['email']
        if not email.strip():
            return jsonify({"prediction": "Error", "spamProbability": 0.0})

        # Predict the probability of the email being spam or ham
        probability = clf.predict_proba([email])[0]
        spam_probability = probability[1] * 100  # assuming index 1 is spam

        # Predict if the email is spam or ham
        prediction = clf.predict([email])[0]
        result = "Spam" if prediction == 1 else "Ham"

        # Return the prediction result as a JSON response
        return jsonify({"prediction": result, "spamProbability": spam_probability})
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"prediction": "Error", "spamProbability": 0.0})

if __name__ == "__main__":
    app.run(debug=True)
