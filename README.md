# 💳 Credit Card Fraud Detection System

A beginner-friendly **Machine Learning project** that detects potentially fraudulent credit card transactions using a **Random Forest Classifier**.

The project also includes an interactive **Streamlit web interface** where users can enter transaction details and receive an instant fraud prediction with a risk score.

## 🚀 Features

* Detects potentially fraudulent transactions
* Uses Random Forest Classification
* Generates a synthetic transaction dataset
* Provides fraud probability/risk score
* Displays transaction risk indicators
* Interactive Streamlit web interface
* Simple and easy-to-understand implementation

## 🧠 Machine Learning Model

The project uses **Random Forest Classifier** from Scikit-learn.

The model considers the following transaction factors:

* Transaction Amount
* Transaction Time
* Location Change
* International Transaction
* Previous Fraud History
* Number of Transactions Today

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* Streamlit

## 📁 Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── fraud_detection.py
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone <your-github-repository-url>
```

Move into the project folder:

```bash
cd Credit-Card-Fraud-Detection
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Machine Learning Model

```bash
python fraud_detection.py
```

The program will train the Random Forest model and display:

* Accuracy
* Classification Report
* Confusion Matrix
* Prediction for a new transaction

## 🌐 Run the Streamlit Application

Start the web interface using:

```bash
streamlit run app.py
```

The application will open in your browser.

Enter transaction information and click:

**🔍 ANALYZE TRANSACTION**

The application will display whether the transaction is:

* 🚨 Fraudulent
* ✅ Legitimate

It also provides a fraud probability and risk indicators.

## 📊 Fraud Detection Logic

The synthetic dataset marks a transaction as fraudulent when one or more predefined conditions are satisfied, such as:

* High transaction amount combined with an international transaction
* Location change
* High number of daily transactions combined with previous fraud history

## ⚠️ Disclaimer

This project uses a **synthetically generated dataset** for educational purposes. It is not intended for use in real-world banking or financial fraud detection systems.

## 👨‍💻 Project Purpose

This project was developed as part of a **Machine Learning Project Series** to practice classification algorithms and build an interactive machine learning web application.

## 📌 Future Improvements

* Use a real-world fraud detection dataset
* Add transaction history
* Improve fraud detection accuracy
* Add data visualizations
* Store transaction results
* Deploy the application online

---

**Machine Learning Project • Random Forest Classification • Streamlit**
