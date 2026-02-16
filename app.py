# app.py
from flask import Flask, request, render_template, send_file
from werkzeug.utils import secure_filename
import os
import logging
import pickle
import numpy as np
from fpdf import FPDF
from config import UPLOAD_FOLDER, LOG_FILE
from ocr_service import extract_text
from db_connection import get_connection

# Load model, encoders, and scaler
model = pickle.load(open('claim_model.pkl', 'rb'))
label_encoders = pickle.load(open('label_encoders.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Flask app setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('logs', exist_ok=True)

# Logging setup
logging.basicConfig(filename=LOG_FILE, level=logging.INFO,
                    format='%(asctime)s:%(levelname)s:%(message)s')


@app.route('/')
def home():
    return render_template('upload.html')


@app.route('/upload', methods=['POST'])
def upload():
    try:
        file = request.files.get('document')
        if not file or file.filename == '':
            return render_template('upload.html', status="Please upload a document.")

        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Extract text from uploaded document
        extracted = extract_text(filepath)
        policy_no = extracted.get("policy_number", "Not Found")

        # Connect to database
        conn = get_connection()
        cursor = conn.cursor()

        # Fetch policy details
        cursor.execute("SELECT customer_name, policy_type, policy_limit FROM policies WHERE policy_number=%s", (policy_no,))
        rec = cursor.fetchone()

        if rec:
            db_customer_name, db_policy_type, policy_limit = rec
            claim_limit = policy_limit  

            try:
                claim_amount = int(str(extracted.get("claim_amount", "0")).replace(",", "").strip())
            except:
                claim_amount = 0

            # Rule-based claim decision
            status = "Approved" if claim_amount <= policy_limit else "Rejected"

            # Save claim record
            cursor.execute(
                "INSERT INTO claims (policy_number, claim_amount, status) VALUES (%s, %s, %s)",
                (policy_no, claim_amount, status)
            )
            conn.commit()
        else:
            db_customer_name = extracted.get("customer_name", "Unknown")
            db_policy_type = extracted.get("policy_type", "Life")
            policy_limit = 0
            claim_amount = 0
            claim_limit = 0
            status = "Policy not found."

        # AI prediction part
        try:
            input_data = {
                'Customer_Age': int(extracted.get("customer_age", 35)) if extracted.get("customer_age") else 35,
                'Policy_Term_Years': int(extracted.get("policy_term_years", 10)) if extracted.get("policy_term_years") else 10,
                'Policy_Type': db_policy_type if db_policy_type else 'Life',
                'Sum_Assured': int(policy_limit),
                'Claim_Amount': int(claim_amount),
                'Claim_Limit': int(claim_limit),
                'Premium_Payment_Status': extracted.get("premium_payment_status", "Paid"),
                'Nominee_Relation': extracted.get("nominee_relation", "Spouse"),
                'Medical_History_Score': int(extracted.get("medical_history_score", 80)) if extracted.get("medical_history_score") else 80,
                'Cause_of_Claim': extracted.get("cause_of_claim", "Natural Death"),
                'Claim_Duration_Days': int(extracted.get("claim_duration_days", 15)) if extracted.get("claim_duration_days") else 15,
                'Documents_Submitted': extracted.get("documents_submitted", "Yes"),
                'Fraud_Flag': int(extracted.get("fraud_flag", 0)) if extracted.get("fraud_flag") else 0
            }

            # Encode categorical columns
            for col, val in list(input_data.items()):
                if col in label_encoders:
                    try:
                        input_data[col] = label_encoders[col].transform([val])[0]
                    except Exception:
                        input_data[col] = 0  # unseen label fallback

            # Predict claim status using ML model
            features = np.array([list(input_data.values())])
            features_scaled = scaler.transform(features)
            pred_numeric = model.predict(features_scaled)[0]
            ml_status = label_encoders['Claim_Status'].inverse_transform([pred_numeric])[0]

        except Exception as e:
            ml_status = f"AI Prediction Error: {e}"

        # sync AI output with rule-based output
        if isinstance(status, str):
            if status.lower() == "rejected":
                ml_status = "Rejected"
            elif status.lower() == "approved" and ml_status.lower() == "rejected":
                ml_status = "Approved"  # override false negatives

        # Fetch recent claim records
        cursor.execute("SELECT policy_number, claim_amount, status FROM claims ORDER BY claim_id DESC LIMIT 5")
        recent = cursor.fetchall()
        cursor.close()
        conn.close()

        logging.info(f"Processed policy: {policy_no} | Rule: {status} | AI: {ml_status}")

        return render_template('upload.html', data=extracted, status=status, ml_status=ml_status, recent=recent)

    except Exception as e:
        logging.error(str(e))
        return render_template('upload.html', status=f"Error occurred: {e}")


@app.route('/download/<policy>')
def download(policy):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM claims WHERE policy_number=%s ORDER BY claim_id DESC LIMIT 1", (policy,))
        claim = cursor.fetchone()
        cursor.close()
        conn.close()

        if not claim:
            return "No claim record found."

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Claim Verification Report", ln=True, align='C')
        pdf.cell(200, 10, txt=f"Policy Number: {claim[1]}", ln=True)
        pdf.cell(200, 10, txt=f"Claim Amount: ₹{claim[2]}", ln=True)
        pdf.cell(200, 10, txt=f"Status: {claim[4]}", ln=True)

        file_path = f"uploads/{policy}_report.pdf"
        os.makedirs("uploads", exist_ok=True)
        pdf.output(file_path)
        return send_file(file_path, as_attachment=True)

    except Exception as e:
        logging.error(str(e))
        return f"Error generating report: {e}"


if __name__ == '__main__':
    app.run(debug=True)

