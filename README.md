LoanIQ — Loan Approval Prediction System

An end-to-end machine learning web application that automates loan eligibility screening by predicting whether a loan application will be Approved or Rejected based on applicant financial and demographic details.

🛠️ Tech Stack

• Machine Learning & Preprocessing: Python, Scikit-Learn (RandomForestClassifier, StandardScaler, LabelEncoder), Imbalanced-Learn (SMOTE), Pandas, NumPy
• Backend API: Flask
• Frontend: HTML, CSS, JavaScript
• Model Serialization: Joblib / Pickle

📊 Model & Pipeline Highlights

• Algorithm: Random Forest Classifier (n_estimators=500, max_depth=12, class_weight="balanced")
• Class Imbalance Handling: Applied SMOTE (Synthetic Minority Over-sampling Technique) on the training split to prevent bias toward majority outcomes
• Input Features: Applicant Income, Co-applicant Income, Loan Amount, Credit History, Gender, Marital Status, Employment Status, Education, and Dependents
• Evaluation Metrics: Evaluated using Accuracy (~85%), Precision, Recall, F1 Score, Confusion Matrix, and ROC-AUC Score

📂 Project Structure


File	Description
train_model.py
	Cleans the dataset, applies SMOTE & scaling, trains the Random Forest model, and saves .pkl artifacts
app.py
	Flask backend API that loads the trained artifacts and serves real-time predictions
loan-approval-app.html
	Interactive frontend web interface for entering applicant details
Loan-Approval-Prediction.csv
	Historical loan applicant dataset used for training and testing
loan_model.pkl
	Saved trained Random Forest classification model
scaler.pkl
	Fitted StandardScaler used during preprocessing and inference
label_encoders.pkl
	Fitted LabelEncoder mappings for categorical features
columns.pkl
	Feature column order reference for model inference
requirements.txt
	Python dependencies required to run the project
Project report.pdf
	Full project documentation, workflow, and evaluation analysis

📂 Project StructureExport to Sheets

🚀 How to Run Locally


1. Clone the Repository

bash
git clone https://github.com/arorabhoomika34-png/Loan-Approval-System.git
cd Loan-Approval-System
Use code with caution.

2. Install Dependencies

bash
pip install -r requirements.txt
Use code with caution.

3. Train the Model (Optional)

Pre-trained .pkl artifacts are already included in this repository. To retrain the model from scratch, ensure Loan-Approval-Prediction.csv is in the project folder and run:
bash
python train_model.py
Use code with caution.

4. Start the Flask Backend

bash
python app.py
Use code with caution.
The server will run locally at http://127.0.0.1:5000.

5. Launch the Frontend


Open loan-approval-app.html in Chrome or any modern web browser while app.py is running in the background.

📝 Important Notes

• Keep all project files inside the same directory so app.py can locate the .pkl files.
• Keep app.py running in your terminal while submitting loan predictions through the browser.
