import pandas as pd

# Load the SMS spam dataset
data = pd.read_csv(
    "datasets/training/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display the first five messages
print(data.head())

# Display the total number of messages
print("\nTotal messages:", len(data))

# Display the number of spam and ham messages
print("\nMessage counts:")
print(data["label"].value_counts())




# Load the Indian SMS testing dataset
test_data = pd.read_csv("datasets/testing/spam_ham_india.csv")

# Display the first five testing messages
print("\nIndian SMS Testing Dataset:")
print(test_data.head())

# Display the column names
print("\nTesting Dataset Columns:")
print(test_data.columns.tolist())

# Display the number of rows and columns
print("\nTesting Dataset Shape:")
print(test_data.shape)





# Import machine learning tools
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Create the spam detection model
model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

# Prepare the training data
X_train = data["message"]
y_train = data["label"]

# Train the model
model.fit(X_train, y_train)

# Confirm that training is complete
print("\nModel training completed successfully!")






# Remove rows with missing messages or labels
test_data = test_data.dropna(subset=["Msg", "Label"]).copy()

# Remove rows containing empty messages
test_data["Msg"] = test_data["Msg"].astype(str).str.strip()
test_data = test_data[test_data["Msg"] != ""]

# Prepare the Indian testing dataset
X_test = test_data["Msg"]
y_test = test_data["Label"]

# Predict spam or ham
y_pred = model.predict(X_test)

# Import evaluation tools
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Testing Results")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Display detailed results
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

# Display the confusion matrix
print("\nConfusion Matrix:")
print(cm)




# Analyze incorrectly classified spam messages
results = pd.DataFrame({
    "Message": X_test.reset_index(drop=True),
    "Actual Label": y_test.reset_index(drop=True),
    "Predicted Label": pd.Series(y_pred)
})

# Find spam messages predicted as ham
missed_spam = results[
    (results["Actual Label"] == "spam") &
    (results["Predicted Label"] == "ham")
]

print("\nSpam Messages Incorrectly Classified as Ham:")
print(missed_spam.head(20).to_string(index=False))

print("\nTotal Missed Spam Messages:", len(missed_spam))
