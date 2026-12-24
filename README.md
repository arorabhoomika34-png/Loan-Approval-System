
============================================
  LoanIQ — AI Loan Approval Prediction System
============================================

PROJECT FILES:
  train_model.py                 -> Trains the ML model, saves .pkl files
  app.py                         -> Flask backend API
  loan-approval-app.html         -> Frontend website
  Loan-Approval-Prediction.csv   -> Dataset
  requirements.txt               -> Python dependencies

--------------------------------------------
HOW TO RUN
--------------------------------------------

STEP 1 — Extract the zip fully
  Right-click zip -> Extract All -> choose a folder
  ⚠️ Do NOT run from inside the zip

STEP 2 — Install dependencies
  Open terminal/cmd inside the extracted folder:
  pip install -r requirements.txt

STEP 3 — Train the model
  python train_model.py
  (Creates loan_model.pkl, scaler.pkl, columns.pkl, label_encoders.pkl)

STEP 4 — Start the backend
  python app.py
  (Runs at http://127.0.0.1:5000)

STEP 5 — Open the frontend
  Open loan-approval-app.html in Chrome or any browser

--------------------------------------------
NOTES
--------------------------------------------
- All files must stay in the same folder
- Run train_model.py before app.py
- Keep app.py running while using the website
- Python 3.9+ recommended
