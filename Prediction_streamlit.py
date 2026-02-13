import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
# ─────────────────────────────────────────
#  PAGE CONFIGURATION
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Employee Attrition Analysis",
    page_icon="👔",
    layout="wide"
)

# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
@st.cache_resource
def load_all_models():
    try:
        attrition_model   = joblib.load('../models/attrition_model.pkl')
        attrition_scaler  = joblib.load('../models/attrition_scaler.pkl')
        feature_names     = joblib.load('../models/feature_names.pkl')
        performance_model  = joblib.load('../models/performance_rating_model.pkl')
        performance_scaler = joblib.load('../models/performance_rating_scaler.pkl')
        perf_features     = joblib.load('../models/performance_feature_names.pkl')
        return (attrition_model, attrition_scaler, feature_names,
                performance_model, performance_scaler, perf_features)
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None, None


(attrition_model, attrition_scaler, feature_names,
 performance_model, performance_scaler, perf_features) = load_all_models()
# ─────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────
st.sidebar.title("Employee Attrition Analysis")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home",
     "🔮 Predict Employee Attrition",
     "⭐ Predict Performance Rating"]
)

# ═══════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════
if page == "🏠 Home":
    st.title("👔 Employee Attrition Analysis System")
    st.markdown("---")

    st.markdown("""
    ### Welcome! This app provides two predictions:

    | Page | Goal | Model Used |
    |------|------|------------|
    | 🔮 Predict Employee Attrition | Will the employee leave? | Random Forest Classifier |
    | ⭐ Predict Performance Rating | What rating will they get? | Random Forest Classifier |

    ### How to Use:
    - Select a page from the **left sidebar**
    - Fill in the employee details
    - Click the **Predict** button
    - View the result and analysis
    """)

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Attrition Model Accuracy", "~88%")
    col2.metric("Performance Model Accuracy", "~85%")
    col3.metric("Dataset Size", "1,469 Employees")

# ═══════════════════════════════════════════
# PAGE 2 — ATTRITION PREDICTION
# ═══════════════════════════════════════════
elif page == "🔮 Predict Employee Attrition":
    st.title("🔮 Predict Employee Attrition")
    st.markdown("Fill in the employee details below to predict attrition risk.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Personal Info")
        age            = st.number_input("Age", 18, 65, 30)
        gender         = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status",
                                      ["Single", "Married", "Divorced"])
        education      = st.selectbox("Education Level",
                                      [1, 2, 3, 4, 5],
                                      format_func=lambda x:
                                      {1:"Below College", 2:"College",
                                       3:"Bachelor", 4:"Master",
                                       5:"Doctor"}[x])
        distance       = st.number_input("Distance From Home (miles)", 1, 30, 5)

    with col2:
        st.subheader("💼 Job Details")
        department     = st.selectbox("Department",
                                      ["Sales", "Research & Development",
                                       "Human Resources"])
        job_level      = st.selectbox("Job Level", [1, 2, 3, 4, 5])
        monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000,
                                         step=500)
        overtime       = st.selectbox("Over Time", ["Yes", "No"])
        stock_option   = st.selectbox("Stock Option Level", [0, 1, 2, 3])

    with col3:
        st.subheader("📊 Satisfaction")
        job_satisfaction  = st.slider("Job Satisfaction",  1, 4, 3)
        job_involvement   = st.slider("Job Involvement",   1, 4, 3)
        env_satisfaction  = st.slider("Environment Satisfaction", 1, 4, 3)
        work_life_balance = st.slider("Work Life Balance", 1, 4, 3)
        years_company     = st.slider("Years at Company",  0, 40, 5)
        years_role        = st.slider("Years in Current Role", 0, 18, 3)

    st.markdown("---")

    if st.button("🎯 Predict Attrition", use_container_width=True):
        if attrition_model is None:
            st.error("Model not loaded. Train your models first!")
        else:
            # Build input dict matching feature_names
            gender_enc  = 1 if gender  == "Male"     else 0
            dept_enc    = 2 if department == "Sales"  else \
                          1 if department == "Research & Development" else 0
            marital_enc = 2 if marital_status == "Single" else \
                          1 if marital_status == "Married" else 0
            ot_enc      = 1 if overtime == "Yes" else 0

            input_dict = {f: 0 for f in feature_names}
            input_dict.update({
                'Age'                    : age,
                'Gender'                 : gender_enc,
                'MaritalStatus'          : marital_enc,
                'Education'              : education,
                'DistanceFromHome'       : distance,
                'Department'             : dept_enc,
                'JobLevel'               : job_level,
                'MonthlyIncome'          : monthly_income,
                'OverTime'               : ot_enc,
                'StockOptionLevel'       : stock_option,
                'JobSatisfaction'        : job_satisfaction,
                'JobInvolvement'         : job_involvement,
                'EnvironmentSatisfaction': env_satisfaction,
                'WorkLifeBalance'        : work_life_balance,
                'YearsAtCompany'         : years_company,
                'YearsInCurrentRole'     : years_role,
            })

            df_input = pd.DataFrame([input_dict])[feature_names]
            scaled   = attrition_scaler.transform(df_input)

            prediction  = attrition_model.predict(scaled)[0]
            probability = attrition_model.predict_proba(scaled)[0][1]

            st.markdown("---")
            st.subheader("📊 Prediction Result")

            col_a, col_b = st.columns(2)

            with col_a:
                if probability > 0.6:
                    st.error(f"🔴 HIGH RISK — Likely to Leave")
                elif probability > 0.4:
                    st.warning(f"🟡 MODERATE RISK — Monitor Closely")
                else:
                    st.success(f"🟢 LOW RISK — Likely to Stay")

                st.metric("Attrition Probability",
                          f"{probability*100:.1f}%")
                st.metric("Prediction",
                          "Will Leave ⚠️" if prediction == 1 else "Will Stay ✅")

            with col_b:
                st.subheader("💡 Analysis")
                if probability > 0.6:
                    st.markdown(f"""
                    An employee aged **{age}**, earning **${monthly_income:,}/month**,
                    with **{years_company} years** at the company, **job satisfaction {job_satisfaction}/4**,
                    and overtime **{overtime}** is at **HIGH RISK** of leaving.

                    **Recommended Actions:**
                    - 📅 Schedule immediate one-on-one meeting
                    - 💰 Review compensation package
                    - 🚀 Discuss career development
                    - ⚖️ Address work-life balance
                    """)
                elif probability > 0.4:
                    st.markdown(f"""
                    An employee aged **{age}**, in **{department}**, with
                    **{years_company} years** at the company is at **MODERATE RISK**.

                    **Recommended Actions:**
                    - 📊 Monitor performance and satisfaction
                    - 💬 Regular check-ins with manager
                    - 🎯 Clarify career growth opportunities
                    """)
                else:
                    st.markdown(f"""
                    An employee aged **{age}**, earning **${monthly_income:,}/month**,
                    with **{years_company} years** tenure and **job satisfaction {job_satisfaction}/4**
                    is **UNLIKELY TO LEAVE**.

                    **Recommended Actions:**
                    - 🌟 Recognize and reward their loyalty
                    - 📈 Provide growth opportunities
                    - 🤝 Use as mentor for junior staff
                    """)


# ═══════════════════════════════════════════
# PAGE 3 — PERFORMANCE RATING PREDICTION
# ═══════════════════════════════════════════
elif page == "⭐ Predict Performance Rating":
    st.title("⭐ Predict Employee Performance Rating")
    st.markdown("Fill in the employee details to predict their performance rating (1–4).")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Personal Info")
        p_age       = st.number_input("Age", 18, 65, 35, key="p_age")
        p_gender    = st.selectbox("Gender",
                                   ["Male", "Female"], key="p_gender")
        p_education = st.selectbox("Education Level",
                                   [1, 2, 3, 4, 5],
                                   format_func=lambda x:
                                   {1:"Below College", 2:"College",
                                    3:"Bachelor", 4:"Master", 5:"Doctor"}[x],
                                   key="p_edu")
        p_marital   = st.selectbox("Marital Status",
                                   ["Single", "Married", "Divorced"],
                                   key="p_marital")
        p_distance  = st.number_input("Distance From Home", 1, 30, 10,
                                      key="p_dist")

    with col2:
        st.subheader("💼 Job Details")
        p_department   = st.selectbox("Department",
                                      ["Sales", "Research & Development",
                                       "Human Resources"], key="p_dept")
        p_job_level    = st.selectbox("Job Level", [1, 2, 3, 4, 5],
                                      key="p_jlevel")
        p_income       = st.number_input("Monthly Income", 1000, 20000, 6000,
                                         step=500, key="p_income")
        p_overtime     = st.selectbox("Over Time", ["Yes", "No"],
                                      key="p_ot")
        p_years_co     = st.slider("Years at Company", 0, 40, 8,
                                   key="p_yco")
        p_years_role   = st.slider("Years in Current Role", 0, 18, 4,
                                   key="p_yrole")
        p_years_promo  = st.slider("Years Since Last Promotion", 0, 15, 2,
                                   key="p_ypromo")

    with col3:
        st.subheader("📊 Engagement")
        p_involvement  = st.slider("Job Involvement",   1, 4, 3, key="p_inv")
        p_job_sat      = st.slider("Job Satisfaction",  1, 4, 3, key="p_jsat")
        p_env_sat      = st.slider("Environment Satisfaction", 1, 4, 3,
                                   key="p_esat")
        p_wlb          = st.slider("Work Life Balance", 1, 4, 3, key="p_wlb")
        p_training     = st.slider("Training Times Last Year", 0, 6, 3,
                                   key="p_train")
        p_total_exp    = st.slider("Total Working Years", 0, 40, 12,
                                   key="p_exp")
        p_stock        = st.selectbox("Stock Option Level", [0, 1, 2, 3],
                                      key="p_stock")
        p_hike         = st.slider("Percent Salary Hike", 10, 25, 14,
                                   key="p_hike")

    st.markdown("---")

    if st.button("⭐ Predict Performance Rating", use_container_width=True):
        if performance_model is None:
            st.error("Performance model not loaded. Train your models first!")
        else:
            # Encode
            p_gender_enc = 1 if p_gender  == "Male" else 0
            p_dept_enc   = 2 if p_department == "Sales" else \
                           1 if p_department == "Research & Development" else 0
            p_marital_enc= 2 if p_marital == "Single" else \
                           1 if p_marital == "Married" else 0
            p_ot_enc     = 1 if p_overtime == "Yes" else 0

            input_dict = {f: 0 for f in perf_features}
            input_dict.update({
                'Age'                    : p_age,
                'Gender'                 : p_gender_enc,
                'MaritalStatus'          : p_marital_enc,
                'Education'              : p_education,
                'DistanceFromHome'       : p_distance,
                'Department'             : p_dept_enc,
                'JobLevel'               : p_job_level,
                'MonthlyIncome'          : p_income,
                'OverTime'               : p_ot_enc,
                'StockOptionLevel'       : p_stock,
                'JobSatisfaction'        : p_job_sat,
                'JobInvolvement'         : p_involvement,
                'EnvironmentSatisfaction': p_env_sat,
                'WorkLifeBalance'        : p_wlb,
                'YearsAtCompany'         : p_years_co,
                'YearsInCurrentRole'     : p_years_role,
                'YearsSinceLastPromotion': p_years_promo,
                'TrainingTimesLastYear'  : p_training,
                'TotalWorkingYears'      : p_total_exp,
                'PercentSalaryHike'      : p_hike,
            })

            df_input = pd.DataFrame([input_dict])[perf_features]
            scaled   = performance_scaler.transform(df_input)

            pred_rating = performance_model.predict(scaled)[0]
            pred_proba  = performance_model.predict_proba(scaled)[0]
            confidence  = max(pred_proba) * 100

            rating_map = {1: "⭐ Low",
                          2: "⭐⭐ Good",
                          3: "⭐⭐⭐ Outstanding",
                          4: "⭐⭐⭐⭐ Excellent"}

            st.markdown("---")
            st.subheader("📊 Prediction Result")

            col_a, col_b = st.columns(2)

            with col_a:
                if pred_rating == 4:
                    st.success(f"🌟 EXCELLENT PERFORMANCE — Rating {pred_rating}/4")
                elif pred_rating == 3:
                    st.info(f"✅ OUTSTANDING PERFORMANCE — Rating {pred_rating}/4")
                elif pred_rating == 2:
                    st.warning(f"🟡 GOOD PERFORMANCE — Rating {pred_rating}/4")
                else:
                    st.error(f"🔴 LOW PERFORMANCE — Rating {pred_rating}/4")

                st.metric("Predicted Rating",
                          rating_map.get(pred_rating, str(pred_rating)))
                st.metric("Model Confidence", f"{confidence:.1f}%")
                st.progress(pred_rating / 4)

            with col_b:
                st.subheader("💡 Analysis")

                if pred_rating >= 4:
                    st.markdown(f"""
                    An employee with **Education Level {p_education}/5**,
                    at **Job Level {p_job_level}/5**, with **{p_years_co} years**
                    at the company, **{p_total_exp} total working years**,
                    **Job Involvement {p_involvement}/4**, and
                    **{p_training} training sessions** last year is predicted
                    to receive an **EXCELLENT** performance rating.

                    **Key Success Factors:**
                    - ✅ High education and job level
                    - ✅ Strong job involvement and commitment
                    - ✅ Long and relevant experience
                    - ✅ Active training participation
                    - ✅ Recognition through salary hike ({p_hike}%)
                    """)

                elif pred_rating == 3:
                    st.markdown(f"""
                    An employee with **Job Level {p_job_level}/5**,
                    **{p_years_co} years** at the company,
                    **{p_total_exp} total working years**, and
                    **Job Involvement {p_involvement}/4** is predicted to
                    receive an **OUTSTANDING** performance rating.

                    **Recommended Actions to Reach Excellent:**
                    - 📚 Pursue higher education or certifications
                    - 🎯 Increase job involvement score
                    - 🏋️ Attend more training sessions
                    - 🚀 Seek senior role or promotion
                    """)

                elif pred_rating == 2:
                    st.markdown(f"""
                    An employee with **Education Level {p_education}/5**,
                    **Job Level {p_job_level}/5**, and **{p_years_co} years**
                    at the company is predicted to receive a **GOOD**
                    performance rating.

                    **Improvement Plan:**
                    - 📊 Increase job involvement and engagement
                    - 📚 Participate in more training sessions
                    - 🎯 Set clear performance goals with manager
                    - 💬 Regular feedback sessions
                    - 🏆 Work towards next promotion
                    """)

                else:
                    st.markdown(f"""
                    This employee is currently predicted to receive a
                    **LOW** performance rating. Immediate support is needed.

                    **Action Plan:**
                    - 🆘 Immediate meeting with HR and manager
                    - 📋 Create a Performance Improvement Plan (PIP)
                    - 🧑‍🏫 Assign a mentor
                    - 📚 Mandatory training sessions
                    - 📅 Monthly progress reviews
                    """)

            # Rating scale reference
            st.markdown("---")
            st.subheader("📋 Performance Rating Scale")
            scale_col1, scale_col2, scale_col3, scale_col4 = st.columns(4)
            scale_col1.metric("Rating 1", "⭐ Low",         "Needs Improvement")
            scale_col2.metric("Rating 2", "⭐⭐ Good",       "Meets Expectations")
            scale_col3.metric("Rating 3", "⭐⭐⭐ Outstanding","Exceeds Expectations")
            scale_col4.metric("Rating 4", "⭐⭐⭐⭐ Excellent", "Top Performer")
