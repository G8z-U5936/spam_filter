import time
import pickle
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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# STEP 1: LOAD AND PREPARE THE COMBINED DATASETS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

TRAINING_DIR = (
    PROJECT_DIR / "datasets" / "combined" / "training"
)

TESTING_DIR = (
    PROJECT_DIR / "datasets" / "combined" / "testing"
)

ENRON_PATH = TRAINING_DIR / "enron_spam_data.csv"

SMS_TRAINING_PATH = TRAINING_DIR / "SMSSpamCollection"

INDIA_TEST_PATH = TESTING_DIR / "spam_ham_india.csv"

TREC_06_PATH = TESTING_DIR / "TREC_06.csv"

TREC_07_PATH = TESTING_DIR / "TREC_07.csv"

MODEL_PATH = PROJECT_DIR / "combined_classifier.pkl"
   

# ------------------------------------------------------------
# STEP 1.1: STANDARDIZE SPAM AND HAM LABELS
# ------------------------------------------------------------

def standardize_label(label):

    if pd.isna(label):
        return None

    label = str(label).strip().lower()

    # Identify spam labels.

    if label in [
        "spam",
        "junk",
        "1",
        "1.0",
        "true",
        "yes"
    ]:
        return "spam"

    # Identify ham labels.

    if label in [
        "ham",
        "legitimate",
        "not spam",
        "non-spam",
        "nonspam",
        "0",
        "0.0",
        "false",
        "no"
    ]:
        return "ham"

    return None
    
# ------------------------------------------------------------
# STEP 1.2: CLEAN MESSAGE TEXT
# ------------------------------------------------------------

def clean_message(message):

    if pd.isna(message):
        return ""

    return str(message).strip().lower()


# ------------------------------------------------------------
# STEP 1.3: LOAD EMAIL TRAINING DATA
# ------------------------------------------------------------

def load_email_training_data():

    print("\nLoading Enron email training dataset...")

    data = pd.read_csv(
        ENRON_PATH,
        encoding="utf-8"
    )

    print("Available Enron columns:")
    print(data.columns.tolist())

    column_mapping = {
        str(column).strip().lower(): column
        for column in data.columns
    }

    # Find the label column.

    label_column = None

    for column_name in [
        "spam/ham",
        "spam_ham",
        "label",
        "labels",
        "category",
        "class",
        "target",
        "type"
    ]:

        if column_name in column_mapping:
            label_column = column_mapping[column_name]
            break

    if label_column is None:

        raise ValueError(
            "Could not find the Enron label column."
        )

    # Find the message column.

    message_column = None

    for column_name in [
        "message",
        "text",
        "email_text",
        "email",
        "body",
        "content"
    ]:

        if column_name in column_mapping:
            message_column = column_mapping[column_name]
            break

    if message_column is None:

        raise ValueError(
            "Could not find the Enron message column."
        )

    # Include the subject when available.

    subject_column = column_mapping.get("subject")

    if subject_column is not None:

        data["message"] = (
            data[subject_column].fillna("").astype(str)
            + " "
            + data[message_column].fillna("").astype(str)
        )

    else:

        data["message"] = (
            data[message_column].fillna("").astype(str)
        )

    data["label"] = data[label_column].apply(
        standardize_label
    )

    data["message"] = data["message"].apply(
        clean_message
    )

    data = data.dropna(subset=["label"])

    data = data[
        (data["message"] != "") &
        (data["label"].isin(["ham", "spam"]))
    ].copy()

    data = data[["label", "message"]]

    print("Email training messages:", len(data))

    print(data["label"].value_counts())

    return data


# ------------------------------------------------------------
# STEP 1.4: LOAD SMS TRAINING DATA
# ------------------------------------------------------------

def load_sms_training_data():

    print("\nLoading SMS Spam Collection dataset...")

    data = pd.read_csv(
        SMS_TRAINING_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        on_bad_lines="skip"
    )

    data["label"] = data["label"].apply(
        standardize_label
    )

    data["message"] = data["message"].apply(
        clean_message
    )

    data = data.dropna(subset=["label"])

    data = data[
        (data["message"] != "") &
        (data["label"].isin(["ham", "spam"]))
    ].copy()

    data = data[["label", "message"]]

    print("SMS training messages:", len(data))

    print(data["label"].value_counts())

    return data


# ------------------------------------------------------------
# STEP 1.5: COMBINE EMAIL AND SMS TRAINING DATA
# ------------------------------------------------------------

email_training_data = load_email_training_data()

sms_training_data = load_sms_training_data()

training_data = pd.concat(
    [email_training_data, sms_training_data],
    ignore_index=True
)

training_data = training_data.drop_duplicates()

training_data = training_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

X_train = training_data["message"]

y_train = training_data["label"]

print("\nCombined training dataset loaded successfully.")

print("Total training messages:", len(training_data))

print("\nCombined training label distribution:")

print(y_train.value_counts())


# ------------------------------------------------------------
# STEP 1.6: LOAD TESTING DATASETS
# ------------------------------------------------------------

def load_testing_dataset(file_path, dataset_name):

    print(f"\nLoading {dataset_name} testing dataset...")

    data = pd.read_csv(
    file_path,
    encoding="utf-8",
    engine="python",
    on_bad_lines="warn"
)

    print("Available columns:", data.columns.tolist())

    column_mapping = {
        str(column).strip().lower(): column
        for column in data.columns
    }

    # Find the label column.

    label_column = None

    for column_name in [
        "label",
        "labels",
        "spam/ham",
        "spam_ham",
        "category",
        "class",
        "target",
        "type",
        "is_spam"
    ]:

        if column_name in column_mapping:
            label_column = column_mapping[column_name]
            break

    if label_column is None:

        raise ValueError(
            f"Could not identify the label column in "
            f"{dataset_name}. Check the displayed columns."
        )

    # Find the message column.

    message_column = None

    for column_name in [
        "message",
        "text",
        "msg",
        "email_text",
        "email",
        "body",
        "content",
        "mail",
        "sms"
    ]:

        if column_name in column_mapping:
            message_column = column_mapping[column_name]
            break

    if message_column is None:

        raise ValueError(
            f"Could not identify the message column in "
            f"{dataset_name}. Check the displayed columns."
        )

    # Include the subject if available.

    subject_column = column_mapping.get("subject")

    if subject_column is not None:

        data["message"] = (
            data[subject_column].fillna("").astype(str)
            + " "
            + data[message_column].fillna("").astype(str)
        )

    else:

        data["message"] = (
            data[message_column].fillna("").astype(str)
        )

    data["label"] = data[label_column].apply(
        standardize_label
    )

    data["message"] = data["message"].apply(
        clean_message
    )

    data = data.dropna(subset=["label"])

    data = data[
        (data["message"] != "") &
        (data["label"].isin(["ham", "spam"]))
    ].copy()

    data = data[["label", "message"]]

    print(f"{dataset_name} messages:", len(data))

    print(data["label"].value_counts())

    return data


# ------------------------------------------------------------
# STEP 1.7: PREPARE THE THREE TESTING DATASETS
# ------------------------------------------------------------

india_test_data = load_testing_dataset(
    INDIA_TEST_PATH,
    "India SMS"
)

trec_06_test_data = load_testing_dataset(
    TREC_06_PATH,
    "TREC-06"
)

trec_07_test_data = load_testing_dataset(
    TREC_07_PATH,
    "TREC-07"
)

testing_datasets = {
    "India SMS": india_test_data,
    "TREC-06": trec_06_test_data,
    "TREC-07": trec_07_test_data
}


# ============================================================
# STEP 2: CREATE THE CLASSIFIER EXPERIMENT CLASS
# ============================================================

class ClassifierExperiment:

    def __init__(self, name, vectorizer, classifier):

        self.name = name

        self.model = Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", classifier)
        ])

    # Train the model.

    def train_model(self, X_train, y_train):

        start_time = time.time()

        self.model.fit(
            X_train,
            y_train
        )

        end_time = time.time()

        training_time = end_time - start_time

        return training_time

    # Predict messages.
    def predict_messages(self, X_test):

    # Check whether the testing dataset is empty.

        if len(X_test) == 0:
            raise ValueError(
                "The testing dataset contains zero messages. "
                "Check the code that passes messages to predict_messages()."
            )

        start_time = time.time()

        predictions = self.model.predict(
            X_test
        )

        end_time = time.time()

        prediction_time = end_time - start_time

        return predictions, prediction_time
    

    # Evaluate the model.


    def evaluate_model(self, y_test, predictions):

        accuracy = accuracy_score(
            y_test,
            predictions
        )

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

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=["ham", "spam"]
        )

        return {
            "Algorithm": self.name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Confusion Matrix": matrix
        }


# ============================================================
# STEP 3: CREATE THE EXPERIMENT MANAGER CLASS
# ============================================================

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
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            ),

            ClassifierExperiment(
                "Linear SVM + TF-IDF",
                TfidfVectorizer(),
                LinearSVC(
                    random_state=42
                )
            ),

            ClassifierExperiment(
                "Decision Tree + TF-IDF",
                TfidfVectorizer(),
                DecisionTreeClassifier(
                    random_state=42
                )
            )
        ]

        return self.experiments


# ============================================================
# STEP 4: CREATE THE EXPERIMENTS
# ============================================================

manager = ExperimentManager()

experiments = manager.create_experiments()

print("\nTotal experiments:", len(experiments))


# ============================================================
# STEP 5: TRAIN ALL MODELS
# ============================================================

for experiment in experiments:

    training_time = experiment.train_model(
        X_train,
        y_train
    )

    print(f"\n{experiment.name} trained successfully.")

    print(
        f"Training time: {training_time:.4f} seconds"
    )

    print("-" * 50)


# ============================================================
# STEP 6: PREDICT TESTING MESSAGES
# ============================================================

all_predictions = {}

for experiment in experiments:

    all_predictions[experiment.name] = {}

    for dataset_name, test_data in testing_datasets.items():

        print(f"\nChecking dataset: {dataset_name}")

        print("Total rows:", len(test_data))

        print("Available columns:", test_data.columns.tolist())

        print(
            "Number of messages:",
            len(test_data["message"])
        )

        print(
            "Missing messages:",
            test_data["message"].isna().sum()
        )

        # Stop if there are no messages.

        if test_data.empty or test_data["message"].empty:

            raise ValueError(
                f"{dataset_name} contains no testing messages."
            )

        predictions, prediction_time = (
            experiment.predict_messages(
                test_data["message"]
            )
        )

        all_predictions[
            experiment.name
        ][dataset_name] = predictions

        print(f"\nModel: {experiment.name}")

        print(f"Dataset: {dataset_name}")

        print(
            f"Prediction time: {prediction_time:.4f} seconds"
        )


# ============================================================
# STEP 7: EVALUATE ALL MODELS
# ============================================================

results_list = []
for experiment in experiments:

    for dataset_name, test_data in testing_datasets.items():

        predictions = all_predictions[
            experiment.name
        ][dataset_name]

        results = experiment.evaluate_model(
            test_data["label"],
            predictions
        )

        results_list.append({
            "Algorithm": results["Algorithm"],
            "Dataset": dataset_name,
            "Accuracy": results["Accuracy"],
            "Precision": results["Precision"],
            "Recall": results["Recall"],
            "F1-Score": results["F1-Score"]
        })

        print(f"\nAlgorithm: {results['Algorithm']}")

        print(f"Dataset: {dataset_name}")

        print(
            f"Accuracy: {results['Accuracy']:.4f}"
        )

        print(
            f"Precision: {results['Precision']:.4f}"
        )

        print(
            f"Recall: {results['Recall']:.4f}"
        )

        print(
            f"F1-Score: {results['F1-Score']:.4f}"
        )

        print("Confusion Matrix:")

        print(results["Confusion Matrix"])

        print("-" * 50)


# ============================================================
# STEP 8: CREATE THE MODEL COMPARISON TABLE
# ============================================================

results_dataframe = pd.DataFrame(results_list)

comparison_table = results_dataframe.pivot(
    index="Algorithm",
    columns="Dataset",
    values="F1-Score"
)

comparison_table["Average F1-Score"] = (
    comparison_table[
        ["India SMS", "TREC-06", "TREC-07"]
    ].mean(axis=1)
)

comparison_table = comparison_table.sort_values(
    by="Average F1-Score",
    ascending=False
)

print("\nMODEL COMPARISON TABLE")

print(
    comparison_table.to_string(
        float_format=lambda value: f"{value:.4f}"
    )
)


# ============================================================
# STEP 9: IDENTIFY THE BEST-PERFORMING CLASSIFIER
# ============================================================

best_model_name = comparison_table.index[0]

best_experiment = next(
    experiment
    for experiment in experiments
    if experiment.name == best_model_name
)

print("\nBEST-PERFORMING CLASSIFIER")

print("Algorithm:", best_model_name)

print(
    "Average F1-Score:",
    round(
        comparison_table.iloc[0]["Average F1-Score"] * 100,
        2
    ),
    "%"
)


# ============================================================
# STEP 10: ANALYZE MISCLASSIFIED SPAM MESSAGES
# ============================================================

print("\nMISCLASSIFIED SPAM MESSAGE ANALYSIS")

for experiment in experiments:

    for dataset_name, test_data in testing_datasets.items():

        predictions = all_predictions[
            experiment.name
        ][dataset_name]

        analysis_data = pd.DataFrame({
            "Message": test_data["message"].reset_index(drop=True),
            "Actual Label": test_data["label"].reset_index(drop=True),
            "Predicted Label": pd.Series(predictions)
        })

        missed_spam = analysis_data[
            (analysis_data["Actual Label"] == "spam") &
            (analysis_data["Predicted Label"] == "ham")
        ]

        print(f"\nAlgorithm: {experiment.name}")

        print(f"Dataset: {dataset_name}")

        print(
            "Missed spam messages:",
            len(missed_spam)
        )

        if not missed_spam.empty:

            print(
                missed_spam.head(10).to_string(index=False)
            )


# ============================================================
# STEP 11: ANALYZE FALSE POSITIVES
# ============================================================

print("\nFALSE POSITIVE ANALYSIS")

for experiment in experiments:

    for dataset_name, test_data in testing_datasets.items():

        predictions = all_predictions[
            experiment.name
        ][dataset_name]

        analysis_data = pd.DataFrame({
            "Message": test_data["message"].reset_index(drop=True),
            "Actual Label": test_data["label"].reset_index(drop=True),
            "Predicted Label": pd.Series(predictions)
        })

        false_positives = analysis_data[
            (analysis_data["Actual Label"] == "ham") &
            (analysis_data["Predicted Label"] == "spam")
        ]

        print(f"\nAlgorithm: {experiment.name}")

        print(f"Dataset: {dataset_name}")

        print(
            "False positives:",
            len(false_positives)
        )

        if not false_positives.empty:

            print(
                false_positives.head(10).to_string(index=False)
            )


# ============================================================
# STEP 12: SAVE THE BEST-PERFORMING MODEL
# ============================================================

with open(MODEL_PATH, "wb") as file:

    pickle.dump(
        best_experiment.model,
        file
    )

print("\nBest-performing model saved successfully!")

print("Model name:", best_model_name)

print("Saved file:", MODEL_PATH)


