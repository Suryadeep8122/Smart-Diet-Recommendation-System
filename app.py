import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- PAGE ----------------
st.set_page_config(page_title="Smart Diet System", layout="wide")
st.title("🥗 AI-Based Smart Diet Recommendation System")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_ml_assets():
    try:
        model = joblib.load('model.pkl')
        scaler = joblib.load('scaler.pkl')
        encoders = joblib.load('encoders.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return model, scaler, encoders, feature_names
    except FileNotFoundError:
        return None, None, None, None

model, scaler, encoders, feature_names = load_ml_assets()

if model is None:
    st.error("⚠️ Model files not found! Please run 'python train_model.py' first to generate the pre-trained model.")
    st.stop()
else:
    st.sidebar.success("✅ Pre-trained model loaded successfully!")

# ---------------- INPUT UI ----------------
st.subheader("Enter Your Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 10, 80)
    gender = st.selectbox("Gender", encoders['Gender'].classes_)
    diet_pref = st.radio("Diet Preference", ["Vegetarian", "Non-Vegetarian"], horizontal=True)
    height = st.number_input("Height (meters)", 1.3, 2.2)
    weight = st.number_input("Weight (kg)", 30, 150)
    favc = st.selectbox("High Calorie Food", encoders['FAVC'].classes_)
    smoke = st.selectbox("Smoking", encoders['SMOKE'].classes_)

with col2:
    fcvc = st.slider("Vegetable Intake", 1, 3)
    ncp = st.slider("Meals per Day", 1, 5)
    ch2o = st.slider("Water Intake (L)", 1.0, 4.0)
    faf = st.slider("Physical Activity", 0.0, 3.0)
    tue = st.slider("Screen Time", 0.0, 3.0)
    caec = st.selectbox("Snacking Habit", encoders['CAEC'].classes_)
    calc = st.selectbox("Alcohol Intake", encoders['CALC'].classes_)
    scc = st.selectbox("Calories Monitoring", encoders['SCC'].classes_)
    family = st.selectbox("Family History", encoders['family_history_with_overweight'].classes_)
    mtrans = st.selectbox("Transport Mode", encoders['MTRANS'].classes_)

# ---------------- CALCULATIONS ----------------
bmi = weight / (height ** 2)
height_cm = height * 100

# ---------------- BUTTON ----------------
if st.button("🔍 Get Recommendation"):

    user_dict = {
        "Gender": gender,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "BMI": bmi,
        "FAVC": favc,
        "FCVC": fcvc,
        "NCP": ncp,
        "CAEC": caec,
        "SMOKE": smoke,
        "CH2O": ch2o,
        "SCC": scc,
        "FAF": faf,
        "TUE": tue,
        "CALC": calc,
        "MTRANS": mtrans,
        "family_history_with_overweight": family
    }

    user = pd.DataFrame([user_dict])

    # Transform categorical features
    for col in user.columns:
        if col in encoders:
            # Safe transform for pandas Series
            user[col] = encoders[col].transform(user[col].astype(str))

    # Reorder structure based on train feature sequence to avoid mismatch
    user = user[feature_names]
    user_scaled = scaler.transform(user)

    pred = model.predict(user_scaled)[0]
    ml_result = encoders['NObeyesdad'].inverse_transform([pred])[0]
    ml_result_text = ml_result.replace('_', ' ')

    # ---------------- OUTPUT ----------------
    st.subheader("🤖 Machine Learning Prediction")
    st.success(f"**AI Predicted Category:** {ml_result_text}")
    
    st.write("---")
    st.subheader("📊 Health Metric Analysis")
    st.write("Calculated BMI:", round(bmi, 2))

    # Evaluate Situation based on ML Model Prediction
    situation = ml_result_text
    if ml_result == "Insufficient_Weight":
        st.info(f"📌 **Action Plan:** Model predicts **{situation}**. You need a **Calorie Surplus** (Weight Gain Diet).")
        diet_type = "Gain"
    elif ml_result == "Normal_Weight":
        st.success(f"📌 **Action Plan:** Model predicts **{situation}**. You need a **Maintenance Diet**.")
        diet_type = "Maintain"
    elif ml_result in ["Overweight_Level_I", "Overweight_Level_II"]:
        st.warning(f"📌 **Action Plan:** Model predicts **{situation}**. You need a **Calorie Deficit** (Weight Loss Diet).")
        diet_type = "Loss"
    else:
        st.error(f"📌 **Action Plan:** Model predicts **{situation}**. You need a **Strict Calorie Deficit** (Weight Loss Diet).")
        diet_type = "Strict Loss"

    # ---------------- MACRONUTRIENTS ----------------
    st.subheader("🔥 Target Calories & Macros")

    # BMR Calculation
    if gender == "Male":
        bmr = 10 * weight + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight + 6.25 * height_cm - 5 * age - 161

    # Activity Multiplier
    if faf < 1:
        activity = 1.2    # Sedentary
    elif faf < 2:
        activity = 1.55   # Moderate
    else:
        activity = 1.9    # Very Active

    maintenance = bmr * activity

    # Target Calories based on body type
    if ml_result == "Insufficient_Weight":
        delta_cal = 500
    elif ml_result == "Normal_Weight":
        delta_cal = 0
    elif ml_result == "Overweight_Level_I":
        delta_cal = -300
    elif ml_result == "Overweight_Level_II":
        delta_cal = -500
    elif ml_result == "Obesity_Type_I":
        delta_cal = -700
    elif ml_result == "Obesity_Type_II":
        delta_cal = -800
    elif ml_result == "Obesity_Type_III":
        delta_cal = -900
    else:
        delta_cal = 0  # Default to maintenance

    target = maintenance + delta_cal

    # Ensure Target Calories never fall below the healthy limit of 1200
    if target < 1200:
        target = 1200
        delta_cal = 1200 - maintenance

    colA, colB = st.columns(2)
    colA.metric(label="Maintenance Calories", value=f"{int(maintenance)} kcal")
    colB.metric(label="Your Daily Target Calories", value=f"{int(target)} kcal", delta=f"{int(delta_cal)} kcal (Adjustment)")

    # Macros
    protein = weight * 1.8 if diet_type == "Gain" else weight * 1.5
    fat = weight * 0.9 if diet_type == "Gain" else weight * 0.7
    carbs = (target - (protein*4 + fat*9)) / 4
    if carbs < 0: carbs = 0

    st.write("##### 🍗 Essential Macronutrients")
    mac1, mac2, mac3 = st.columns(3)
    mac1.write(f"**Protein:** {int(protein)} g")
    mac2.write(f"**Carbs:** {int(carbs)} g")
    mac3.write(f"**Fats:** {int(fat)} g")

    # ---------------- SMART FOOD SYSTEM ----------------
    st.write("---")
    st.subheader("🍽️ Personalized Meal Plan")

    if diet_type == "Gain":
        pre_workout = "Banana & Peanut Butter or Handful of Almonds"
        breakfast = ["Banana & Oats Shake", "2 Paneer/Cheese Parathas", "Nuts"]
        if diet_pref == "Non-Vegetarian":
            lunch = ["Rice", "Thick Dal", "2 Roti", "Chicken Curry", "Full-fat Curd"]
            dinner = ["Rice", "Mutton/Egg Curry", "Mixed Sabji"]
        else:
            lunch = ["Rice", "Thick Dal", "2 Roti", "Potato/Paneer Sabji", "Full-fat Curd"]
            dinner = ["Rice", "Soya Chunks Curry", "Mixed Sabji"]
        snacks = ["Peanut Butter Sandwich", "Roasted Chana", "Milk"]
        
    elif diet_type == "Maintain":
        pre_workout = "1 Apple or Black Coffee"
        if diet_pref == "Non-Vegetarian":
            breakfast = ["Poha or Upma", "Boiled Egg", "1 Fruit"]
            lunch = ["1-2 Roti", "Dal", "Chicken Curry", "Curd"]
        else:
            breakfast = ["Poha or Upma", "Milk / Almonds", "1 Fruit"]
            lunch = ["1-2 Roti", "Dal", "Green Vegetable", "Curd"]
        snacks = ["Green Tea", "Makhana / Roasted Chana"]
        dinner = ["Soup", "Light Rice or 1 Roti", "Mixed Sabji"]
        
    elif diet_type == "Loss":
        pre_workout = "Black Coffee or Warm Water & Lemon"
        if diet_pref == "Non-Vegetarian":
            breakfast = ["Oats/Dalia", "2 Boiled Egg Whites", "Papaya"]
            dinner = ["Clear Soup", "Grilled Chicken Tikka", "Steamed Veggies"]
        else:
            breakfast = ["Oats/Dalia", "Moong Dal Chilla", "Papaya"]
            dinner = ["Clear Soup", "Grilled Paneer", "Steamed Veggies"]
        lunch = ["1 Multigrain Roti", "Thin Dal", "Lots of Salad", "Green Sabji"]
        snacks = ["Green Tea", "Cucumber/Carrot Sticks or Makhana"]
        
    else: # Strict Loss
        pre_workout = "Warm Water with Lemon & Honey"
        breakfast = ["Green Smoothie", "Sprouts Salad", "Black Tea"]
        lunch = ["Large Bowl of Salad", "1 Bowl Dal", "Lauki/Tori Sabji"]
        snacks = ["Green Tea", "Handful of Pomegranate seeds"]
        if diet_pref == "Non-Vegetarian":
            dinner = ["Clear Chicken Broth", "2 Boiled Eggs"]
        else:
            dinner = ["Vegetable Soup", "Soya/Paneer Bhurji (Less Oil)"]

    st.write("🏋️ **Wake up / Pre-workout:**", pre_workout)
    st.write("🌅 **Breakfast:**", ", ".join(breakfast))
    st.write("🍛 **Lunch:**", ", ".join(lunch))
    st.write("🍲 **Snacks:**", ", ".join(snacks))
    st.write("🌙 **Dinner:**", ", ".join(dinner))

    # ---------------- EXTRA HEALTH ----------------
    st.write("---")
    st.subheader("💡 Situational Health Tips")

    if ch2o < 2:
        st.warning("💧 You consume less water. Try to drink at least **2.5 to 3 Liters** daily.")
    
    if int(faf) == 0:
        st.warning("🏃 Your physical activity is very low. Start with a **30-minute daily walk**.")

    if fcvc < 2:
        st.warning("🥦 Your vegetable intake is low. Add more **green veggies and fiber**.")

    if favc == encoders['FAVC'].transform(["yes"])[0]:
        st.error("🍔 You frequently eat high-calorie/junk food. Try to replace it with **fruits, makhana, or nuts**.")

    if smoke == encoders['SMOKE'].transform(["yes"])[0]:
        st.error("🚭 Smoking directly impacts metabolism and health. **Please consider quitting**.")

    st.success("✅ Follow this routine consistently for 21 days for visible results!")