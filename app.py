import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---------------------------
# 🧠 Load the trained model
# ---------------------------
# Make sure your model file path is correct
model_path = 'diabetes_model.sav'
loaded_model = pickle.load(open(model_path, 'rb'))

# ---------------------------
# 🔍 Prediction Function
# ---------------------------
def diabete_data_prediction(weight, height, blood_glucose,
                            physical_activity, diet, medication_adherence,
                            sleep_hours, hydration_level, stress_level, bmi):
    """
    Predicts diabetes risk and returns prediction with risk score.
    """

    # Feature order must match training
    feature_order = [
        'weight', 'height', 'blood_glucose', 'physical_activity',
        'diet', 'medication_adherence', 'sleep_hours', 'hydration_level',
        'stress_level', 'bmi'
    ]

    # Create DataFrame for prediction
    new_data = pd.DataFrame([{
        'weight': weight,
        'height': height,
        'blood_glucose': blood_glucose,
        'physical_activity': physical_activity,
        'diet': diet,
        'medication_adherence': medication_adherence,
        'sleep_hours': sleep_hours,
        'hydration_level': hydration_level,
        'stress_level': stress_level,
        'bmi': bmi
    }])

    # Reorder columns exactly
    new_data = new_data[feature_order]

    # Predict using the loaded model
    predicted_diabete = loaded_model.predict(new_data)
    new_data['risk_score'] = predicted_diabete
    new_data['diabetes_prediction'] = new_data['risk_score'].apply(
        lambda x: 'Diabetes' if x > 61 else 'No Diabetes'
    )

    return new_data


# ---------------------------
# 🎨 Streamlit UI
# ---------------------------
def main():
    st.title("🩺 Diabetes Prediction App")
    st.write("Enter patient details to predict diabetes risk:")

    # User inputs
    weight = st.number_input("Weight (kg)", 0.0, 300.0, 77.0)
    height = st.number_input("Height (cm)", 0.0, 250.0, 170.0)
    blood_glucose = st.number_input("Blood Glucose (mg/dL)", 0.0, 500.0, 120.0)
    physical_activity = st.number_input("Physical Activity (0=No,1=Yes)", 0, 1, 0)
    diet = st.number_input("Diet (0=Unhealthy,1=Healthy)", 0, 1, 1)
    medication_adherence = st.number_input("Medication Adherence (0=No,1=Yes)", 0, 1, 1)
    sleep_hours = st.number_input("Sleep Hours", 0.0, 24.0, 6.0)
    hydration_level = st.number_input("Hydration Level (0=Low,1=Good)", 0, 1, 1)
    stress_level = st.number_input("Stress Level (1-10)", 1, 10, 3)
    bmi = st.number_input("BMI", 0.0, 60.0, 25.0)

    # Prediction Button
    if st.button("🔮 Predict Diabetes"):
        prediction_df = diabete_data_prediction(weight, height, blood_glucose,
                                                physical_activity, diet, medication_adherence,
                                                sleep_hours, hydration_level, stress_level, bmi)

        # Display prediction result
        if prediction_df['diabetes_prediction'][0] == 'Diabetes':
            st.error("🚨 The patient is predicted to have **Diabetes**.")
        else:
            st.success("✅ The patient is predicted to **NOT have Diabetes**.")

        # Show prediction details
        st.write("### 📊 Prediction Details")
        st.dataframe(prediction_df)

        # ---------------------------
        # 📈 Plot numeric patient features
        # ---------------------------
        numeric_features = [
            'weight', 'height', 'blood_glucose', 'physical_activity',
            'diet', 'medication_adherence', 'sleep_hours', 'hydration_level',
            'stress_level', 'bmi'
        ]

        values = prediction_df.loc[0, numeric_features]

        plt.figure(figsize=(12, 6))
        plt.bar(numeric_features, values, color='skyblue')
        plt.title(f"Patient Features - Prediction: {prediction_df['diabetes_prediction'][0]}")
        plt.ylabel('Value')

        for i, v in enumerate(values):
            plt.text(i, v + 0.5, str(v), ha='center', fontsize=10)

        st.pyplot(plt)


# ---------------------------
# 🚀 Run the app
# ---------------------------
if __name__ == "__main__":
    main()
