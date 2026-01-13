import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)

common_symptoms = {
    "abdominal pain": ["severe abdominal pain", "stomach cramps", "abdominal tenderness", "lower right quadrant pain"],
    "chest pain": ["chest tightness", "chest pressure", "radiating pain to left arm", "crushing chest pain"],
    "headache": ["severe headache", "migraine", "throbbing head pain", "worst headache of life"],
    "difficulty breathing": ["shortness of breath", "wheezing", "unable to catch breath", "respiratory distress"],
    "fever": ["high temperature", "chills", "sweating", "fever of 102+"],
    "broken bone": ["severe pain", "swelling", "deformity", "inability to move affected area"],
    "laceration": ["deep cut", "bleeding wound", "gash", "puncture wound"],
    "allergic reaction": ["hives", "swelling", "itching", "anaphylaxis"],
    "back pain": ["severe back pain", "radiating pain", "difficulty moving", "muscle spasms"],
    "dizziness": ["vertigo", "lightheadedness", "fainting", "loss of balance"]
}

diagnoses = {
    "abdominal pain": ["appendicitis", "gallstones", "kidney stones", "gastritis", "pancreatitis", "diverticulitis"],
    "chest pain": ["heart attack", "angina", "costochondritis", "pulmonary embolism", "GERD"],
    "headache": ["migraine", "tension headache", "cluster headache", "intracranial hemorrhage", "meningitis"],
    "difficulty breathing": ["asthma exacerbation", "pneumonia", "COPD", "pulmonary embolism", "COVID-19"],
    "fever": ["influenza", "pneumonia", "urinary tract infection", "COVID-19", "sepsis"],
    "broken bone": ["fracture - simple", "fracture - compound", "fracture - stress", "fracture - compression"],
    "laceration": ["wound requiring sutures", "puncture wound", "complex laceration", "wound with foreign body"],
    "allergic reaction": ["mild allergic reaction", "anaphylaxis", "medication reaction", "food allergy"],
    "back pain": ["lumbar strain", "herniated disc", "sciatica", "spinal stenosis", "kidney infection"],
    "dizziness": ["vertigo", "orthostatic hypotension", "inner ear infection", "stroke", "TIA"]
}

procedure_costs = {
    "CT scan": 3000,
    "MRI": 2500,
    "X-ray": 500,
    "ultrasound": 600,
    "blood tests": 300,
    "urinalysis": 150,
    "urine culture": 200,
    "blood cultures": 500,
    "lumbar puncture": 1200,
    "EKG": 300,
    "troponin test": 250,
    "D-dimer test": 300,
    "COVID test": 150,
    "influenza test": 120,
    "H. pylori test": 180,
    "appendectomy": 10000,
    "cholecystectomy": 12000,
    "lithotripsy": 8000,
    "endoscopy": 2000,
    "ERCP": 5000,
    "cardiac catheterization": 15000,
    "stent placement": 20000,
    "IV fluids": 500,
    "IV antibiotics": 800,
    "pain management": 300,
    "medication administration": 200,
    "anticoagulation": 400,
    "steroids": 250,
    "oxygen therapy": 350,
    "nebulizer treatment": 300,
    "casting": 800,
    "surgical reduction": 5000,
    "bracing": 500,
    "wound cleaning": 200,
    "suturing": 800,
    "tetanus shot": 100,
    "foreign body removal": 1000,
    "surgical repair": 3000,
    "antihistamine administration": 150,
    "epinephrine administration": 300,
    "observation": 400,
    "counseling": 200,
    "education": 100,
    "physical therapy referral": 150,
    "steroid injection": 800,
    "head maneuvers": 200,
    "medication adjustment": 100,
    "balance testing": 400,
    "thrombolytic therapy": 10000,
    "neurology consult": 500,
    "neurosurgery consult": 600,
    "pulmonary function tests": 400,
    "carotid ultrasound": 600,
    "chest X-ray": 400,
    "stress test": 1200,
    "physical exam": 200,
    "vasopressors": 1000,
    "antiviral medication": 300,
    "CT angiogram": 3500,
    "supportive care": 350,
    "antihistamines": 200
}

procedures = {
    "appendicitis": ["CT scan", "blood tests", "appendectomy"],
    "gallstones": ["ultrasound", "ERCP", "cholecystectomy"],
    "kidney stones": ["CT scan", "urinalysis", "pain management", "lithotripsy"],
    "gastritis": ["endoscopy", "H. pylori test", "medication administration"],
    "pancreatitis": ["CT scan", "blood tests", "IV fluids", "pain management"],
    "diverticulitis": ["CT scan", "blood tests", "IV antibiotics"],
    "heart attack": ["EKG", "troponin test", "cardiac catheterization", "stent placement"],
    "angina": ["EKG", "stress test", "medication administration"],
    "costochondritis": ["physical exam", "pain management"],
    "pulmonary embolism": ["CT angiogram", "D-dimer test", "anticoagulation"],
    "GERD": ["medication administration", "counseling"],
    "migraine": ["pain management", "IV fluids", "medication administration"],
    "tension headache": ["pain management", "physical exam"],
    "cluster headache": ["oxygen therapy", "pain management"],
    "intracranial hemorrhage": ["CT scan", "MRI", "neurosurgery consult"],
    "meningitis": ["lumbar puncture", "blood cultures", "IV antibiotics"],
    "asthma exacerbation": ["nebulizer treatment", "steroids", "oxygen therapy"],
    "pneumonia": ["chest X-ray", "blood tests", "IV antibiotics", "oxygen therapy"],
    "COPD": ["pulmonary function tests", "steroids", "oxygen therapy"],
    "COVID-19": ["COVID test", "chest X-ray", "oxygen therapy", "medication administration"],
    "influenza": ["influenza test", "IV fluids", "antiviral medication"],
    "urinary tract infection": ["urinalysis", "urine culture", "IV antibiotics"],
    "sepsis": ["blood cultures", "IV antibiotics", "IV fluids", "vasopressors"],
    "fracture - simple": ["X-ray", "casting", "pain management"],
    "fracture - compound": ["X-ray", "surgical reduction", "casting", "IV antibiotics"],
    "fracture - stress": ["X-ray", "MRI", "casting", "pain management"],
    "fracture - compression": ["X-ray", "pain management", "bracing"],
    "wound requiring sutures": ["wound cleaning", "suturing", "tetanus shot"],
    "puncture wound": ["wound cleaning", "tetanus shot", "IV antibiotics"],
    "complex laceration": ["wound cleaning", "surgical repair", "IV antibiotics"],
    "wound with foreign body": ["wound cleaning", "foreign body removal", "suturing", "tetanus shot"],
    "mild allergic reaction": ["antihistamine administration", "observation"],
    "anaphylaxis": ["epinephrine administration", "IV fluids", "steroids", "antihistamines"],
    "medication reaction": ["supportive care"],
    "food allergy": ["antihistamine administration", "education"],
    "lumbar strain": ["pain management", "physical therapy referral"],
    "herniated disc": ["MRI", "pain management", "neurosurgery consult"],
    "sciatica": ["pain management", "steroid injection"],
    "spinal stenosis": ["MRI", "pain management", "neurosurgery consult"],
    "kidney infection": ["urinalysis", "IV antibiotics", "pain management"],
    "vertigo": ["medication administration", "head maneuvers"],
    "orthostatic hypotension": ["IV fluids", "medication adjustment"],
    "inner ear infection": ["medication administration", "balance testing"],
    "stroke": ["CT scan", "MRI", "thrombolytic therapy", "neurology consult"],
    "TIA": ["CT scan", "MRI", "carotid ultrasound", "neurology consult"]
}

insurance_types = {
    "uninsured": 1.0,
    "medicare": 0.5,
    "medicaid": 0.4,
    "private": 0.7
}

n_records = 500
records = []

for i in range(n_records):
    symptom_category = random.choice(list(common_symptoms.keys()))
    specific_symptoms = random.sample(common_symptoms[symptom_category], k=random.randint(1, 3))
    
    diagnosis = random.choice(diagnoses[symptom_category])
    
    selected_procedures = procedures[diagnosis]
    
    base_cost = sum(procedure_costs[proc] for proc in selected_procedures)
    
    facility_fee = random.randint(800, 2500)
    variation = random.uniform(0.8, 1.2)  
    total_base_cost = int((base_cost + facility_fee) * variation)
    
    insurance = random.choice(list(insurance_types.keys()))
    discount = insurance_types[insurance]
    adjusted_cost = int(total_base_cost * discount)
    
    days_ago = random.randint(1, 730)
    visit_date = (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d')
    
    severity = random.randint(1, 10)
    
    record = {
        "patient_id": f"P{i:04d}",
        "visit_date": visit_date,
        "symptoms": ", ".join(specific_symptoms),
        "symptom_category": symptom_category,
        "diagnosis": diagnosis,
        "procedures": ", ".join(selected_procedures),
        "severity": severity,
        "insurance_type": insurance,
        "base_cost": total_base_cost,
        "adjusted_cost": adjusted_cost,
        "zip_code": f"{random.randint(10000, 99999)}"
    }
    
    records.append(record)

synthetic_er_data = pd.DataFrame(records)
synthetic_er_data.to_csv("synthetic_er_data.csv", index=False)

print(f"Generated {n_records} synthetic ER visit records and saved to synthetic_er_data.csv")
synthetic_er_data.head()