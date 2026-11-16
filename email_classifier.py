# ============================================================
# STEP 1: IMPORT ALL REQUIRED LIBRARIES
# ============================================================

import os
import re
import time
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# STEP 2: DEFINE TRAINING DATASET PATHS
# ============================================================


# Identify the project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Training dataset paths
ENRON_TRAIN_PATH = (
    PROJECT_DIR / "datasets" / "email" / "training" / "enron_spam_data.csv"
)

LING_TRAIN_PATH = (
    PROJECT_DIR / "datasets" / "email" / "training"
    / "lingspam_public" / "bare"
)


# ============================================================
# STEP 3: LOAD ENRON DATASET
# ============================================================

enron_data = pd.read_csv(ENRON_TRAIN_PATH)
# Display the actual column names.

print("Enron columns:", enron_data.columns.tolist())

# ============================================================
# STEP 4: LOAD LING-SPAM DATASET
# ============================================================

emails = []

for file_path in LING_TRAIN_PATH.rglob("*"):
    if file_path.is_file() and file_path.suffix.lower() == ".txt":

        email_text = file_path.read_text(encoding="latin-1")

        label = (
            "spam"
            if file_path.name.lower().startswith("spmsg")
            else "ham"
        )

        emails.append({
            "text": email_text,
            "label": label
        })

ling_data = pd.DataFrame(emails)

print("Ling-Spam dataset shape:", ling_data.shape)
print("\nLabel distribution:")
print(ling_data["label"].value_counts())


# ============================================================
# STEP 5: CLEAN EMAIL TEXT
# ============================================================

def clean_text(text):
    # Convert text to lowercase
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# STEP 6: PREPARE ENRON DATASET
# ============================================================

# Combine the email subject and body into one text column.
enron_data["text"] = (
    enron_data["Subject"].fillna("").astype(str)
    + " "
    + enron_data["Message"].fillna("").astype(str)
)

# Rename the original label column to "label".
enron_data = enron_data.rename(columns={"Spam/Ham": "label"})

# Keep only the required columns.
enron_data = enron_data[["text", "label"]].copy()

# Remove unnecessary spaces and standardize the labels.
enron_data["label"] = enron_data["label"].astype(str).str.strip().str.lower()

# Display the prepared dataset.
print("\nPrepared Enron dataset:")
print(enron_data.head())

print("\nEnron dataset shape:", enron_data.shape)
print("\nEnron label distribution:")
print(enron_data["label"].value_counts())


# ============================================================
# STEP 7: PREPARE LING-SPAM DATASET
# ============================================================

# Remove rows with missing email text or labels
ling_data = ling_data.dropna(subset=["text", "label"])

# Clean email text
ling_data["text"] = ling_data["text"].apply(clean_text)

# Remove empty emails and duplicate records
ling_data = ling_data[ling_data["text"] != ""]
ling_data = ling_data.drop_duplicates()


# ============================================================
# STEP 8: COMBINE DATASETS
# ============================================================

combined_data = pd.concat(
    [enron_data, ling_data],
    ignore_index=True
)

# Remove duplicate records and shuffle the dataset
combined_data = combined_data.drop_duplicates()
combined_data = combined_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ============================================================
# STEP 9: DISPLAY RESULTS
# ============================================================

print("\nCombined dataset shape:", combined_data.shape)
print("\nLabel distribution:")
print(combined_data["label"].value_counts())

print("\nSample records:")
print(combined_data.head())

print("\nMissing values:")
print(combined_data[["text", "label"]].isnull().sum())

# ============================================================
# STEP 9A: PREPARE THE TRAINING VARIABLES
# ============================================================

# Extract email text from the combined training dataset.
X_train = combined_data["text"]

# Extract the corresponding spam/ham labels.
y_train = combined_data["label"]

# Display the number of training emails.
print("\nTraining data prepared successfully.")
print("Training emails:", len(X_train))
print("Training labels:", len(y_train))





# ============================================================
# STEP 10: DEFINE TESTING DATASET PATHS
# ============================================================

TREC06_PATH = PROJECT_DIR / "datasets" / "email" / "testing" / "TREC_06.csv"
TREC07_PATH = PROJECT_DIR / "datasets" / "email" / "testing" / "TREC_07.csv"
CEAS_PATH = PROJECT_DIR / "datasets" / "email" / "testing" / "CEAS_08.csv"

SPAMASSASSIN_SPAM_PATH = PROJECT_DIR / "datasets" / "email" / "testing" / "spam"
SPAMASSASSIN_HAM_PATH = PROJECT_DIR / "datasets" / "email" / "testing" / "easy_ham"


# ============================================================
# STEP 11: STANDARDIZE EMAIL LABELS
# ============================================================

def standardize_label(label):
    # Convert the label to lowercase text
    label = str(label).strip().lower()

    # Standardize common label formats
    label_mapping = {
        "spam": "spam",
        "junk": "spam",
        "1": "spam",
        "ham": "ham",
        "legitimate": "ham",
        "not spam": "ham",
        "non-spam": "ham",
        "0": "ham"
    }

    return label_mapping.get(label)


# ============================================================
# STEP 12: LOAD AND PREPARE CSV TESTING DATASETS
# ============================================================

def prepare_csv_test(file_path, text_column, label_column):
    # Load the CSV testing dataset.
    data = pd.read_csv(
    file_path,
    engine="python",
    on_bad_lines="warn"
    )

    # Display the actual column names for debugging.
    print(f"\nCSV file: {file_path.name}")
    print("Actual columns:", data.columns.tolist())
    # Combine subject and body if the requested text column is missing.
    if text_column not in data.columns:
        if "subject" in data.columns and "body" in data.columns:
            data["text"] = (
                data["subject"].fillna("").astype(str)
                + " "
                + data["body"].fillna("").astype(str)
            )
            text_column = "text"
        else:
            raise ValueError(
                f"Cannot find the text column in {file_path.name}. "
                f"Available columns: {data.columns.tolist()}"
            )

    # Check that the label column exists.
    if label_column not in data.columns:
        raise ValueError(
            f"Cannot find label column '{label_column}' "
            f"in {file_path.name}. "
            f"Available columns: {data.columns.tolist()}"
        )

    # Keep only the required columns.
    data = data[[text_column, label_column]].copy()

    # Standardize the column names.
    data.columns = ["text", "label"]

    # Remove missing email text and standardize labels.
    data["text"] = data["text"].fillna("").astype(str)
    data["label"] = (
        data["label"].astype(str).str.strip().str.lower()
    )

    # Return the prepared testing dataset.
    return data

# ============================================================
# STEP 13: LOAD AND PREPARE SPAMASSASSIN DATA
# ============================================================

def prepare_email_folder(folder_path, label):
    # Store the email records
    emails = []

    # Read email files from the folder and its subfolders
    for file_path in folder_path.rglob("*"):
        if file_path.is_file():
            try:
                # Read the email content
                email_text = file_path.read_text(encoding="latin-1")

                # Clean email text using the existing function
                email_text = clean_text(email_text)

                # Store non-empty email records
                if email_text:
                    emails.append({
                        "text": email_text,
                        "label": label
                    })

            except OSError as error:
                print(f"Could not read {file_path}: {error}")

    # Convert email records into a DataFrame
    data = pd.DataFrame(emails, columns=["text", "label"])

    # Remove duplicate records
    data = data.drop_duplicates()

    # Display dataset information
    print(f"\nSpamAssassin {label} dataset")
    print("Shape:", data.shape)

    return data

# ==============================================================
# STEP 14: PREPARE CEAS 08, TREC 06, AND TREC 07
# ==============================================================

# Replace the column names below with the actual names in your CSV files
ceas_test_data = prepare_csv_test(
    CEAS_PATH,
    text_column="text",
    label_column="label"
)

trec06_test_data = prepare_csv_test(
    TREC06_PATH,
    text_column="text",
    label_column="label"
)        

trec07_test_data = prepare_csv_test(
    TREC07_PATH,
    text_column="text",
    label_column="label"
)


# ============================================================
# STEP 15: PREPARE SPAMASSASSIN SPAM AND HAM
# ============================================================

# Load emails from the spam folder
spamassassin_spam_data = prepare_email_folder(
    SPAMASSASSIN_SPAM_PATH,
    "spam"
)

# Load emails from the easy_ham folder
spamassassin_ham_data = prepare_email_folder(
    SPAMASSASSIN_HAM_PATH,
    "ham"
)


# ============================================================
# STEP 16: COMBINE SPAMASSASSIN TESTING DATA
# ============================================================

# Combine spam and legitimate emails
spamassassin_test_data = pd.concat(
    [
        spamassassin_spam_data,
        spamassassin_ham_data
    ],
    ignore_index=True
)

# Display the combined dataset information
print("\nSpamAssassin testing dataset")
print("Shape:", spamassassin_test_data.shape)
print(spamassassin_test_data["label"].value_counts())


# ============================================================
# STEP 17: DISPLAY TESTING DATASET SUMMARY
# ============================================================

# Store the prepared testing datasets separately
testing_datasets = {
    "CEAS 08": ceas_test_data,
    "TREC 06": trec06_test_data,
    "TREC 07": trec07_test_data,
    "SpamAssassin": spamassassin_test_data
}

# Display the size and label distribution of each dataset
for name, data in testing_datasets.items():
    print(f"\n{name}")
    print("Total emails:", len(data))
    print("Missing values:")
    print(data[["text", "label"]].isnull().sum())
    print("Label distribution:")
    print(data["label"].value_counts())

# ============================================================
# STEP 17A: PREPARE THE TESTING VARIABLES
# ============================================================

# Combine all four testing datasets.
testing_data = pd.concat(
    list(testing_datasets.values()),
    ignore_index=True
)

# Standardize labels such as 0, 1, ham, and spam.
testing_data["label"] = testing_data["label"].apply(
    standardize_label
)

# Remove rows with unknown labels or missing email text.
testing_data = testing_data.dropna(
    subset=["text", "label"]
)

testing_data["text"] = testing_data["text"].astype(str)

# Extract email text and labels.
X_test = testing_data["text"]
y_test = testing_data["label"]

# Display the testing data information.
print("\nTesting data prepared successfully.")
print("Testing emails:", len(X_test))
print("Testing labels:", len(y_test))
print("\nTesting label distribution:")
print(y_test.value_counts())

# ============================================================
# STEP 18: CREATE THE CLASSIFIER EXPERIMENT CLASS
# ============================================================

class ClassifierExperiment:

    def __init__(self, name, vectorizer, classifier):

        # Store the name of the experiment.
        self.name = name

        # Create a pipeline that connects text vectorization
        # with the selected machine-learning classifier.
        self.model = Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", classifier)
        ])

    # --------------------------------------------------------
    # FUNCTION 1: TRAIN THE MODEL
    # --------------------------------------------------------

    def train_model(self, X_train, y_train):

        # Record the training start time.
        start_time = time.time()

        # Train the complete pipeline using training data.
        self.model.fit(X_train, y_train)

        # Record the training end time.
        end_time = time.time()

        # Calculate the total training time.
        training_time = end_time - start_time

        # Return the training duration.
        return training_time

    # --------------------------------------------------------
    # FUNCTION 2: PREDICT EMAILS
    # --------------------------------------------------------

    def predict_emails(self, X_test):

        # Record the prediction start time.
        start_time = time.time()

        # Predict whether each email is spam or ham.
        predictions = self.model.predict(X_test)

        # Record the prediction end time.
        end_time = time.time()

        # Calculate the prediction duration.
        prediction_time = end_time - start_time

        # Return predictions and prediction duration.
        return predictions, prediction_time

    # --------------------------------------------------------
    # FUNCTION 3: EVALUATE THE MODEL
    # --------------------------------------------------------

    def evaluate_model(self, y_test, predictions):

        # Calculate overall classification accuracy.
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        # Calculate precision for the spam class.
        precision = precision_score(
            y_test,
            predictions,
            pos_label="spam",
            zero_division=0
        )

        # Calculate recall for the spam class.
        recall = recall_score(
            y_test,
            predictions,
            pos_label="spam",
            zero_division=0
        )

        # Calculate the F1-score for the spam class.
        f1 = f1_score(
            y_test,
            predictions,
            pos_label="spam",
            zero_division=0
        )

        # Calculate the confusion matrix.
        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=["ham", "spam"]
        )

        # Return all evaluation results in a dictionary.
        return {
            "Algorithm": self.name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Confusion Matrix": matrix
        }



# ============================================================
# STEP 19: CREATE THE EXPERIMENT MANAGER CLASS
# ============================================================

class ExperimentManager:

    def __init__(self):

        # Store all classification experiments.
        self.experiments = []

    def create_experiments(self):

        # Create experiments using different vectorizers
        # and machine-learning classification algorithms.
        self.experiments = [

            # Experiment 1: Naive Bayes with CountVectorizer
            ClassifierExperiment(
                "Naive Bayes + CountVectorizer",
                CountVectorizer(),
                MultinomialNB()
            ),

            # Experiment 2: Naive Bayes with TF-IDF
            ClassifierExperiment(
                "Naive Bayes + TF-IDF",
                TfidfVectorizer(),
                MultinomialNB()
            ),

            # Experiment 3: Logistic Regression with TF-IDF
            ClassifierExperiment(
                "Logistic Regression + TF-IDF",
                TfidfVectorizer(),
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            ),

            # Experiment 4: Linear SVM with TF-IDF
            ClassifierExperiment(
                "Linear SVM + TF-IDF",
                TfidfVectorizer(),
                LinearSVC(random_state=42)
            ),

            # Experiment 5: Decision Tree with TF-IDF
            ClassifierExperiment(
                "Decision Tree + TF-IDF",
                TfidfVectorizer(),
                DecisionTreeClassifier(random_state=42)
            ),

            # Experiment 6: Random Forest with TF-IDF
            ClassifierExperiment(
                "Random Forest + TF-IDF",
                TfidfVectorizer(),
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                )
            ),

            # Experiment 7: Voting Classifier with TF-IDF
            ClassifierExperiment(
                "Voting Classifier + TF-IDF",
                TfidfVectorizer(),
                VotingClassifier(
                    estimators=[
                        ("nb", MultinomialNB()),

                        ("lr", LogisticRegression(
                            max_iter=1000,
                            random_state=42
                        )),

                        ("svm", LinearSVC(
                            random_state=42
                        ))
                    ],
                    voting="hard"
                )
            ),

            # Experiment 8: Stacking Classifier with TF-IDF
            ClassifierExperiment(
                "Stacking Classifier + TF-IDF",
                TfidfVectorizer(),
                StackingClassifier(
                    estimators=[
                        ("nb", MultinomialNB()),

                        ("lr", LogisticRegression(
                            max_iter=1000,
                            random_state=42
                        )),

                        ("svm", LinearSVC(
                            random_state=42
                        ))
                    ],
                    final_estimator=LogisticRegression(
                        max_iter=1000,
                        random_state=42
                    ),
                    cv=3,
                    n_jobs=-1
                )
            )
        ]

        # Return all eight experiments.
        return self.experiments


# ============================================================
# STEP 20: CREATE THE EXPERIMENTS
# ============================================================

# Create an object of the ExperimentManager class.
manager = ExperimentManager()

# Create all eight classification experiments.
experiments = manager.create_experiments()

# Display the total number of experiments.
print("\nTotal experiments:", len(experiments))


# ============================================================
# STEP 21: TRAIN ALL MODELS
# ============================================================

for experiment in experiments:

    # Train the current experiment using the training dataset.
    training_time = experiment.train_model(
        X_train,
        y_train
    )

    # Display the training results.
    print(f"\nModel: {experiment.name}")
    print("Training completed successfully.")
    print(f"Training time: {training_time:.4f} seconds")
    print("-" * 50)

# ============================================================
# STEP 22: PREDICT TESTING EMAILS
# ============================================================

# Store predictions from all experiments.
all_predictions = {}

for experiment in experiments:

    # Predict the labels of the testing emails.
    predictions, prediction_time = experiment.predict_emails(
        X_test
    )

    # Store predictions using the experiment name as the key.
    all_predictions[experiment.name] = predictions

    # Display prediction information.
    print(f"\nModel: {experiment.name}")
    print("Email prediction completed successfully.")
    print(f"Prediction time: {prediction_time:.4f} seconds")
    print("-" * 50)

# ============================================================
# STEP 23: EVALUATE ALL MODELS
# ============================================================

for experiment in experiments:

    # Retrieve the predictions made by the current model.
    predictions = all_predictions[experiment.name]

    # Evaluate the model using the actual and predicted labels.
    results = experiment.evaluate_model(
        y_test,
        predictions
    )

    # Display the evaluation results.
    print(f"\nModel: {results['Algorithm']}")

    print(f"Accuracy: {results['Accuracy']:.4f}")

    print(f"Precision: {results['Precision']:.4f}")

    print(f"Recall: {results['Recall']:.4f}")

    print(f"F1-Score: {results['F1-Score']:.4f}")

    print("Confusion Matrix (rows: actual, columns: predicted):")
    print("Label order: ham, spam")
    print(results["Confusion Matrix"])
    print("-" * 50)

# ============================================================
# STEP 24: CREATE THE MODEL COMPARISON TABLE
# ============================================================

def create_comparison_table(experiments, all_predictions, y_test):

    # Store the evaluation results of every experiment.
    results_list = []

    for experiment in experiments:

        # Retrieve the predictions for the current model.
        predictions = all_predictions[experiment.name]

        # Calculate the evaluation metrics.
        results = experiment.evaluate_model(
            y_test,
            predictions
        )

        # Store the metrics in a dictionary.
        results_list.append({
            "Algorithm": results["Algorithm"],
            "Accuracy": results["Accuracy"],
            "Precision": results["Precision"],
            "Recall": results["Recall"],
            "F1-Score": results["F1-Score"]
        })

    # Convert the results into a Pandas DataFrame.
    comparison_table = pd.DataFrame(results_list)

    # Rank the models by F1-score, highest first.
    comparison_table = comparison_table.sort_values(
        by="F1-Score",
        ascending=False
    ).reset_index(drop=True)

    return comparison_table


# Create the comparison table.
comparison_table = create_comparison_table(
    experiments,
    all_predictions,
    y_test
)

# Display the comparison table.
print("\nMODEL COMPARISON TABLE")
print("=" * 90)
print(comparison_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print("=" * 90)

# ============================================================
# STEP 25: IDENTIFY THE BEST-PERFORMING CLASSIFIER
# ============================================================

# Select the first row of the sorted comparison table.
best_model = comparison_table.iloc[0]

# Display the best-performing model and its evaluation scores.
print("\nBEST-PERFORMING CLASSIFIER")
print("=" * 50)

print("Algorithm:", best_model["Algorithm"])

print(
    "Accuracy:",
    round(best_model["Accuracy"] * 100, 2),
    "%"
)

print(
    "Precision:",
    round(best_model["Precision"] * 100, 2),
    "%"
)

print(
    "Recall:",
    round(best_model["Recall"] * 100, 2),
    "%"
)

print(
    "F1-Score:",
    round(best_model["F1-Score"] * 100, 2),
    "%"
)

print("=" * 50)

# ============================================================
# STEP 26: ANALYZE MISCLASSIFIED SPAM EMAILS
# ============================================================

print("\nMISCLASSIFIED SPAM EMAIL ANALYSIS")
print("=" * 60)

for experiment in experiments:

    # Retrieve predictions for the current model.
    predictions = all_predictions[experiment.name]

    # Combine email text, actual labels, and predicted labels.
    results = pd.DataFrame({
        "Email": X_test.reset_index(drop=True),
        "Actual Label": y_test.reset_index(drop=True),
        "Predicted Label": pd.Series(predictions)
    })

    # Find spam emails incorrectly classified as ham.
    missed_spam = results[
        (results["Actual Label"] == "spam") &
        (results["Predicted Label"] == "ham")
    ]

    # Display the analysis results.
    print(f"\nClassifier: {experiment.name}")

    print("Total missed spam emails:", len(missed_spam))

    if not missed_spam.empty:

        print("\nExamples of missed spam emails:")

        print(
            missed_spam.head(10).to_string(index=False)
        )

    else:
        print("No spam emails were incorrectly classified as ham.")

    print("-" * 60)


    # ============================================================
# STEP 27: ANALYZE FALSE POSITIVES
# ============================================================

print("\nLEGITIMATE EMAILS INCORRECTLY CLASSIFIED AS SPAM")
print("=" * 60)

for experiment in experiments:

    # Retrieve predictions for the current model.
    predictions = all_predictions[experiment.name]

    # Combine email text, actual labels, and predicted labels.
    results = pd.DataFrame({
        "Email": X_test.reset_index(drop=True),
        "Actual Label": y_test.reset_index(drop=True),
        "Predicted Label": pd.Series(predictions)
    })

    # Find legitimate emails incorrectly classified as spam.
    false_positives = results[
        (results["Actual Label"] == "ham") &
        (results["Predicted Label"] == "spam")
    ]

    # Display the analysis results.
    print(f"\nClassifier: {experiment.name}")

    print("Total false positives:", len(false_positives))

    if not false_positives.empty:

        print("\nExamples of false positives:")

        print(
            false_positives.head(10).to_string(index=False)
        )

    else:
        print("No legitimate emails were incorrectly classified as spam.")

    print("-" * 60)


# ============================================================
# STEP 28: SAVE THE BEST-PERFORMING MODEL
# ============================================================

# Find the name of the best-performing algorithm.
best_model_name = comparison_table.iloc[0]["Algorithm"]

# Retrieve the experiment containing the trained model.
best_experiment = next(
    experiment
    for experiment in experiments
    if experiment.name == best_model_name
)

# Create the path for saving the model.
model_path = PROJECT_DIR / "email_classifier.pkl"

# Save the complete trained pipeline.
with open(model_path, "wb") as file:
    pickle.dump(best_experiment.model, file)

# Display the saving results.
print("\nBEST-PERFORMING MODEL SAVED SUCCESSFULLY!")
print("-" * 50)

print("Algorithm:", best_model_name)
print("Saved file:", model_path.name)
print("File location:", model_path.resolve())

print("-" * 50)
