from ucimlrepo import fetch_ucirepo

# Fetch the UCI SMS Spam Collection

sms_data = fetch_ucirepo(id=228)

# Extract SMS messages and their labels

X = sms_data.data.features
y = sms_data.data.targets

print("Dataset loaded successfully!")
print("Messages:")
print(X.head())

print("\nLabels:")
print(y.head())

print("\nTotal messages:", len(X))