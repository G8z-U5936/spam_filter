Spam Filter – SMS, Email & Combined Spam Detection

A Machine Learning-based Spam Detection System that identifies unwanted and suspicious messages across SMS, Email, and Combined datasets.

The project uses Natural Language Processing (NLP), TF-IDF feature extraction, and Machine Learning techniques to classify messages as Spam or Ham (Not Spam).

---

📌 Project Overview

The Spam Filter project consists of three independent classification models:

1. SMS Spam Classifier – Detects spam messages in SMS.
2. Email Spam Classifier – Identifies spam emails.
3. Combined Spam Classifier – Detects spam using combined SMS and Email datasets.

Each classifier has its own Python file, training and testing datasets, and saved Pickle model.

The application provides a web-based interface where users can select a detection model, enter a message, and analyze whether it is spam or legitimate.

---

✨ Features

- SMS Spam Detection
- Email Spam Detection
- Combined Spam Detection
- Text Preprocessing
- TF-IDF Feature Extraction
- Machine Learning Classification
- Separate Training and Testing Datasets
- Three Independently Saved Models
- Pickle Model Persistence
- Web-Based User Interface
- Spam and Ham Classification

---

🖥️ Application Screenshots

1. Spam Detection System – Home Page

"Spam Detection Home Page" (screenshots\screenshot.png)

2. Spam Detection Interface

"Spam Detection Interface" (screenshots\Screenshot_1 2026-11-15 193612.png)
"Spam Detection Interface" (screenshots\Screenshot_2 2026-11-15 201255.png)
"Spam Detection Interface" (screenshots\Screenshot_3 2026-11-15 201622.png)

The application interface provides three classification options:

- SMS Spam Detection
- Email Spam Detection
- Combined Spam Detection

Users can enter a message and click Analyze Message to get the classification result.

---

📂 Project Structure

Spam-Filter/
│
├── sms_classifier.py
├── email_classifier.py
├── combined_classifier.py
│
├── sms_classifier.pkl
├── email_classifier.pkl
├── combined_classifier.pkl
│
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
│
├── datasets/
│   │
│   ├── SMS/
│   │   ├── training/
│   │   │   ├── README
│   │   │   └── SMS Spam Collection/
│   │   │
│   │   └── testing/
│   │       └── spam_ham_India.csv
│   │
│   ├── email/
│   │   ├── training/
│   │   │   ├── lingspam_public/
│   │   │   └── enron_spam_data.csv
│   │   │
│   │   └── testing/
│   │       ├── easy_ham/
│   │       ├── spam/
│   │       ├── CEAS_08.csv
│   │       ├── TREC_06.csv
│   │       └── TREC_07.csv
│   │
│   └── combined/
│       ├── training/
│       │   ├── enron_spam_data.csv
│       │   ├── SMS Spam Collection/
│       │   |__ README                  
│       │   
│       │
│       └── testing/
│           ├── spam_ham_India.csv
│           ├── TREC_06.csv
│           └── TREC_07.csv
│
├── templates/
│   └── index.html
│
├── static/
│   ├── script.js
│   └── style.css
│
├── screenshots/
│   ├── screenshots\screenshot.png
│   |── screenshots\Screenshot_1 2026-11-15 193612.png
|   |__ screenshots\Screenshot_2 2026-11-15 201255.png
|   |__ screenshots\Screenshot_3 2026-11-15 201622.png
│
└── myenv/

---

📊 Datasets Used

The project uses three separate dataset categories for training and testing.

1. SMS Dataset

Training Datasets:

- SMS Spam Collection
- Dataset README file

Testing Dataset:

- spam_ham_India.csv

The SMS classifier is trained using the SMS Spam Collection dataset and tested using an Indian SMS spam/ham dataset.

2. Email Dataset

Training Datasets:

- Ling-Spam Dataset
- Enron Spam Dataset (enron_spam_data.csv)

Testing Datasets:

- Easy Ham
- Spam
- CEAS_08.csv
- TREC_06.csv
- TREC_07.csv

These datasets are used for training and evaluating the Email Spam Classifier.

3. Combined Dataset

Training Datasets:

- Enron Spam Dataset
- SMS Spam Collection

Testing Datasets:
spam_ham_India.csv
TREC_06.csv
TREC_07.csv

The combined classifier uses SMS and Email datasets to develop a broader spam detection model.

🛠️ Technologies Used
Technology
Purpose
Python
Main programming language
Machine Learning
Spam classification
NLP
Text processing
Scikit-learn
Machine Learning and TF-IDF
Pandas
Dataset handling
Pickle
Saving and loading trained models
HTML
Web page structure
CSS
Interface styling
JavaScript
Frontend functionality
Flask
Web framework, if used in the application
Additional required libraries are mentioned in requirements.txt.

⚙️ Installation and Setup
Follow these steps to run the project on your local machine.
Step 1: Clone the Repository
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
Step 2: Open the Project Directory
cd Spam-Filter
Step 3: Create a Virtual Environment
python -m venv myenv
Step 4: Activate the Virtual Environment
Windows:
myenv\Scripts\activate
Linux / macOS:
source myenv/bin/activate
Step 5: Install Required Libraries
pip install -r requirements.txt

▶️ Running the Application
Run the application's actual entry-point Python file.
For example, if your entry-point file is app.py:
python app.py
Open the local URL displayed in your terminal to access the web application.

🤖 Machine Learning Models
The project contains three separately trained and saved Pickle models.
Model File
Description
SMS_classifier.pkl
Trained SMS Spam Detection Model
email_classifier.pkl
Trained Email Spam Detection Model
combined_classifier.pkl
Trained Combined Spam Detection Model
Classification Files
Python File
Function
SMS_classifier.py
SMS Spam Classification
email_classifier.py
Email Spam Classification
combined_classifier.py
Combined Spam Classification
The trained models are saved using Pickle so that they can be loaded and reused without training them again.

🔐 Environment Configuration
The project contains the following configuration files:
.env – Stores local environment variables.
.env.example – Provides an example environment configuration.
.gitignore – Specifies files and folders that should not be tracked by Git.
Sensitive information should never be uploaded to a public GitHub repository.
📄 Requirements
All required Python libraries are listed in:
requirements.txt
Install them using:
pip install -r requirements.txt

🚀 Future Enhancements
The following features can be considered for future development:
Real-Time Spam Detection
Spam Probability and Confidence Scores
Confusion Matrix Visualization
Machine Learning Algorithm Comparison
Improved User Interface
Additional Dataset Integration
These are proposed enhancements and are not necessarily implemented in the current version.










