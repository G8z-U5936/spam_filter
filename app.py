from pathlib import Path
import pickle
from flask import Flask, render_template, request

# --------------------------------------------------
# STEP 1: Create the Flask application
# --------------------------------------------------

app = Flask(__name__)

# --------------------------------------------------
# STEP 2: Define project and model file paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "sms": PROJECT_DIR / "sms_classifier.pkl",
    "email": PROJECT_DIR / "email_classifier.pkl",
    "combined": PROJECT_DIR / "combined_classifier.pkl",
}

# --------------------------------------------------
# STEP 3: Load the three trained models
# --------------------------------------------------

def load_model(model_path):
    """
    Load a trained machine learning model from a
    pickle file.
    """

    if not model_path.exists():
        print(f"Warning: Model file not found: {model_path.name}")
        return None

    try:
        with open(model_path, "rb") as file:
            model = pickle.load(file)

        print(f"Successfully loaded: {model_path.name}")
        return model

    except Exception as error:
        print(f"Could not load {model_path.name}: {error}")
        return None


models = {
    model_name: load_model(model_path)
    for model_name, model_path in MODEL_PATHS.items()
}


# --------------------------------------------------
# STEP 4: Convert model predictions into readable labels
# --------------------------------------------------

def format_prediction(prediction):
    """
    Convert a model prediction into SPAM or HAM.
    """

    label = str(prediction).strip().lower()

    if label in {"spam", "1", "1.0", "true"}:
        return "SPAM"

    if label in {
        "ham",
        "legitimate",
        "not spam",
        "non-spam",
        "nonspam",
        "0",
        "0.0",
        "false",
    }:
        return "HAM"

    return str(prediction).upper()


# --------------------------------------------------
# STEP 5: Predict whether a message is spam
# --------------------------------------------------

def predict_message(message, model_name):
    """
    Predict whether the supplied message is spam
    using the selected trained model.
    """

    model = models.get(model_name)

    if model is None:
        raise ValueError(
            f"The {model_name} model could not be loaded. "
            "Check that its .pkl file exists and is valid."
        )

    if not message.strip():
        raise ValueError("Please enter a message first.")

    # The saved model should be a complete pipeline
    # that includes its vectorizer and classifier.
    prediction = model.predict([message])[0]

    return format_prediction(prediction)


# --------------------------------------------------
# STEP 6: Display the home page and handle predictions
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None
    message = ""
    selected_model = "combined"

    if request.method == "POST":

        # Read the user's message from the HTML form.
        message = request.form.get("message", "").strip()

        # Read the selected model.
        selected_model = request.form.get(
            "model", "combined"
        ).strip().lower()

        # Check whether the selected model is valid.
        if selected_model not in MODEL_PATHS:
            error = "Please select a valid detection model."

        elif not message:
            error = "Please enter a message to analyze."

        else:
            try:
                result = predict_message(
                    message,
                    selected_model
                )

            except Exception as exception:
                error = str(exception)
                app.logger.exception(
                    "Message prediction failed."
                )

    # Send the result and other values to the HTML page.
    return render_template(
        "index.html",
        result=result,
        error=error,
        message=message,
        selected_model=selected_model,
    )


# --------------------------------------------------
# STEP 7: Start the Flask development server
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False, port=7000)

