import joblib
import numpy as np

model = joblib.load("model.pkl")

print("Enter Patient Details")

pregnancies = float(input("Pregnancies: "))
glucose = float(input("Glucose: "))
blood_pressure = float(input("Blood Pressure: "))
skin_thickness = float(input("Skin Thickness: "))
insulin = float(input("Insulin: "))
bmi = float(input("BMI: "))
dpf = float(input("Diabetes Pedigree Function: "))
age = float(input("Age: "))

patient = np.array([[
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    dpf,
    age
]])

prediction = model.predict(patient)

if prediction[0] == 1:
    print("\nPrediction: Diabetes Detected")
else:
    print("\nPrediction: No Diabetes")