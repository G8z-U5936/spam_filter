from ucimlrepo import fetch_ucirepo

# Fetch the SMS Spam Collection
sms_data = fetch_ucirepo(id=228)

# Extract messages and labels
X = sms_data.data.features
y = sms_data.data.targets

# Display the first five records
print(X.head())
print(y.head())