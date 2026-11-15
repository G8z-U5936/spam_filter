import time
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
    StackingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================================
#  STEP 1: LOAD THE DATASETS
# =====================================================

# Step 1: Load the training dataset
data = pd.read_csv(
    "datasets/sms/training/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)
# print(data)

# Step 2: Load the testing dataset
test_data = pd.read_csv(
    "datasets/sms/testing/spam_ham_india.csv"
)


# Step 3: Clean the training dataset
data = data.dropna(subset=["label", "message"]).copy()

data["label"] = data["label"].astype(str).str.strip().str.lower()
data["message"] = data["message"].astype(str).str.strip().str.lower()

data = data[
    (data["message"] != "") &
    (data["label"].isin(["ham", "spam"]))
].copy()


# Step 4: Clean the testing dataset
test_data = test_data.dropna(subset=["Msg", "Label"]).copy()

test_data["Msg"] = test_data["Msg"].astype(str).str.strip().str.lower()
test_data["Label"] = test_data["Label"].astype(str).str.strip().str.lower()

test_data = test_data[
    (test_data["Msg"] != "") &
    (test_data["Label"].isin(["ham", "spam"]))
].copy()

 
# Step 5: Prepare training and testing data
X_train = data["message"]
y_train = data["label"]

X_test = test_data["Msg"]
y_test = test_data["Label"]


print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))
print("Dataset preparation completed!")


# =====================================================
# STEP 2: CREATE THE CLASSIFIER EXPERIMENT CLASS
# =====================================================

class ClassifierExperiment:
    def __init__(self, name, vectorizer, classifier):
        self.name = name

        self.model = Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", classifier)
        ])

    def train_model(self, X_train, y_train):

        start_time = time.time()

        self.model.fit(X_train, y_train)

        end_time = time.time()

        training_time = end_time - start_time

        return training_time

    def predict_messages(self, X_test):

        start_time = time.time()

        predictions = self.model.predict(X_test)

        end_time = time.time()

        prediction_time = end_time - start_time

        return predictions, prediction_time
    
    def evaluate_model(self, y_test, predictions):

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            pos_label="spam",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            pos_label="spam",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            pos_label="spam",
            zero_division=0
        )

        matrix = confusion_matrix(y_test, predictions)

        return {
            "Algorithm": self.name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Confusion Matrix": matrix
        }

# =====================================================
# STEP 3: CREATE THE EXPERIMENT MANAGER CLASS
# =====================================================

class ExperimentManager:

    def __init__(self):
        self.experiments = []

    def create_experiments(self):

        self.experiments = [

            ClassifierExperiment(
                "Naive Bayes + CountVectorizer",
                CountVectorizer(),
                MultinomialNB()
            ),

            ClassifierExperiment(
                "Naive Bayes + TF-IDF",
                TfidfVectorizer(),
                MultinomialNB()
            ),

            ClassifierExperiment(
                "Logistic Regression + TF-IDF",
                TfidfVectorizer(),
                LogisticRegression(max_iter=1000)
            ),

            ClassifierExperiment(
                "Linear SVM + TF-IDF",
                TfidfVectorizer(),
                LinearSVC()
            ),

            ClassifierExperiment(
                "Decision Tree + TF-IDF",
                TfidfVectorizer(),
                DecisionTreeClassifier(random_state=42)
            ),

            ClassifierExperiment(
                "Random Forest + TF-IDF",
                TfidfVectorizer(),
                RandomForestClassifier(random_state=42)
            )
        ]

        return self.experiments

# =====================================================
# STEP 4: CREATE THE EXPERIMENTS
# =====================================================

manager = ExperimentManager()

experiments = manager.create_experiments()

print("\nTotal experiments:", len(experiments))

# =====================================================
# STEP 5: TRAIN ALL MODELS
# =====================================================

for experiment in experiments:

    training_time = experiment.train_model(
        X_train,
        y_train
    )

    print(f"{experiment.name} trained successfully.")
    print(f"Training time: {training_time:.4f} seconds")
    print("-" * 50)

# =====================================================
# STEP 6: PREDICT TESTING MESSAGES
# =====================================================

all_predictions = {}

for experiment in experiments:

    predictions, prediction_time = experiment.predict_messages(
        X_test
    )

    all_predictions[experiment.name] = predictions

    print(f"Model: {experiment.name}")
    print(f"Prediction time: {prediction_time:.4f} seconds")
    print("-" * 50)

# =====================================================
# STEP 7: EVALUATE ALL MODELS
# =====================================================

for experiment in experiments:

    predictions = all_predictions[experiment.name]

    results = experiment.evaluate_model(
        y_test,
        predictions
    )

    print(f"Model: {results['Algorithm']}")

    print(f"Accuracy: {results['Accuracy']:.4f}")

    print(f"Precision: {results['Precision']:.4f}")

    print(f"Recall: {results['Recall']:.4f}")

    print(f"F1-Score: {results['F1-Score']:.4f}")

    print("Confusion Matrix:")
    print(results["Confusion Matrix"])

    print("-" * 50)

# =====================================================
# STEP 8: CREATE THE MODEL COMPARISON TABLE
# =====================================================

def create_comparison_table(experiments, all_predictions, y_test):

    results_list = []

    for experiment in experiments:

        predictions = all_predictions[experiment.name]

        results = experiment.evaluate_model(
            y_test,
            predictions
        )

        results_list.append({
            "Algorithm": results["Algorithm"],
            "Accuracy": results["Accuracy"],
            "Precision": results["Precision"],
            "Recall": results["Recall"],
            "F1-Score": results["F1-Score"]
        })

    comparison_table = pd.DataFrame(results_list)

    comparison_table = comparison_table.sort_values(
        by="F1-Score",
        ascending=False
    )

    return comparison_table


comparison_table = create_comparison_table(
    experiments,
    all_predictions,
    y_test
)

print("\nMODEL COMPARISON TABLE")
print(comparison_table.to_string(index=False))


# =====================================================
# STEP 9: IDENTIFY THE BEST-PERFORMING CLASSIFIER
# =====================================================

best_model = comparison_table.iloc[0]

print("\nBEST-PERFORMING CLASSIFIER")
print("-" * 50)

print("Algorithm:", best_model["Algorithm"])
print("Accuracy:", round(best_model["Accuracy"] * 100, 2), "%")
print("Precision:", round(best_model["Precision"] * 100, 2), "%")
print("Recall:", round(best_model["Recall"] * 100, 2), "%")
print("F1-Score:", round(best_model["F1-Score"] * 100, 2), "%")


# =====================================================
# STEP 10: ANALYZE MISCLASSIFIED SPAM MESSAGES
# =====================================================

print("\nMISCLASSIFIED SPAM MESSAGE ANALYSIS")
print("=" * 60)

for experiment in experiments:

    predictions = all_predictions[experiment.name]

    # Combine actual and predicted labels with the messages
    results = pd.DataFrame({
        "Message": X_test.reset_index(drop=True),
        "Actual Label": y_test.reset_index(drop=True),
        "Predicted Label": pd.Series(predictions)
    })

    # Find spam messages incorrectly predicted as ham
    missed_spam = results[
        (results["Actual Label"] == "spam") &
        (results["Predicted Label"] == "ham")
    ]

    print(f"\nClassifier: {experiment.name}")

    print("Total missed spam messages:", len(missed_spam))

    if not missed_spam.empty:
        print("\nExamples of missed spam messages:")

        print(
            missed_spam.head(10).to_string(index=False)
        )
    else:
        print("No spam messages were incorrectly classified as ham.")

    print("-" * 60)


# =====================================================
# STEP 11: ANALYZE FALSE POSITIVES
# =====================================================

print("\nLEGITIMATE MESSAGES INCORRECTLY CLASSIFIED AS SPAM")
print("=" * 60)

for experiment in experiments:

    predictions = all_predictions[experiment.name]

    results = pd.DataFrame({
        "Message": X_test.reset_index(drop=True),
        "Actual Label": y_test.reset_index(drop=True),
        "Predicted Label": pd.Series(predictions)
    })

    false_positives = results[
        (results["Actual Label"] == "ham") &
        (results["Predicted Label"] == "spam")
    ]

    print(f"\nClassifier: {experiment.name}")
    print("Total false positives:", len(false_positives))

    if not false_positives.empty:
        print("\nExamples:")

        print(
            false_positives.head(10).to_string(index=False)
        )

    print("-" * 60)


# =====================================================
# STEP 12: SAVE THE BEST-PERFORMING MODEL
# =====================================================

import pickle

# Find the best-performing experiment
best_model_name = comparison_table.iloc[0]["Algorithm"]

best_experiment = next(
    experiment
    for experiment in experiments
    if experiment.name == best_model_name
)

# Save the trained model
with open("sms_classifier.pkl", "wb") as file:
    pickle.dump(best_experiment.model, file)

print("\nBest-performing model saved successfully!")
print("Model name:", best_model_name)
print("Saved file: sms_classifier.pkl")

























