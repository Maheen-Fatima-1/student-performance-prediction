import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Performance Prediction", layout="wide")

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

@st.cache_data
def load_data():
    df = pd.read_excel("combined_processed_dataset.xlsx")
    df = df.fillna(df.mean())
    return df

df = load_data()

st.sidebar.title("Student Performance App")
page = st.sidebar.radio("Select Page:", ["Dataset Overview", "EDA & Visuals", "Model Results", "Prediction"])

if page == "Dataset Overview":
    st.title("Dataset Overview")
    st.dataframe(df.head(10))
    st.write(f"Dataset Shape: {df.shape}")

elif page == "EDA & Visuals":
    st.title("Exploratory Data Analysis")
    targets = ["S-I", "S-II", "Final"]
    for col in targets:
        fig, ax = plt.subplots(figsize=(6,3))
        sns.histplot(df[col], kde=True, bins=20, ax=ax, color="skyblue")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(12,6))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(10,4))
    sns.boxplot(data=df[targets], ax=ax, palette="pastel")
    st.pyplot(fig)

elif page == "Model Results":
    st.title("Model Performance Results")
    data = {
        "RQ": ["RQ1", "RQ1", "RQ1", "RQ2", "RQ2", "RQ2", "RQ3", "RQ3", "RQ3"],
        "Model": [
            "Linear Regression", "Multiple Regression", "Dummy Regressor",
            "Linear Regression", "Multiple Regression", "Dummy Regressor",
            "Linear Regression", "Multiple Regression", "Dummy Regressor"
        ],
        "MAE": [1.537051, 1.436946, 1.707042, 1.679468, 1.419958, 2.037119, 1.269452, 1.285474, 2.209119],
        "RMSE": [1.954346, 1.752037, 2.204960, 2.007166, 1.676982, 2.559095, 1.562628, 1.580208, 2.571930],
        "R2": [0.209316, 0.364542, -0.006472, 0.381878, 0.568517, -0.004801, 0.630755, 0.622401, -0.000278]
    }
    results_df = pd.DataFrame(data)
    st.dataframe(results_df)

    st.subheader("Model Comparison Graphs")
    fig, ax = plt.subplots(figsize=(12,6))
    sns.barplot(data=results_df, x="RQ", y="MAE", hue="Model", ax=ax)
    ax.set_title("Comparison of Models by MAE")
    st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(12,6))
    sns.barplot(data=results_df, x="RQ", y="RMSE", hue="Model", ax=ax)
    ax.set_title("Comparison of Models by RMSE")
    st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(12,6))
    sns.barplot(data=results_df, x="RQ", y="R2", hue="Model", ax=ax)
    ax.set_title("Comparison of Models by R²")
    st.pyplot(fig)

elif page == "Prediction":
    st.title("Predict Student Scores")
    As_cols = [c for c in df.columns if c.startswith("As:")]
    Qz_cols = [c for c in df.columns if c.startswith("Qz:")]
    
    with st.form("prediction_form"):
        st.subheader("Assignments (0-10)")
        As_inputs = [st.number_input(col, min_value=0.0, max_value=10.0, value=5.0) for col in As_cols]
        st.subheader("Quizzes (0-10)")
        Qz_inputs = [st.number_input(col, min_value=0.0, max_value=10.0, value=5.0) for col in Qz_cols]
        submitted = st.form_submit_button("Predict Scores")
    
    if submitted:
        input_dict = {As_cols[i]: [As_inputs[i]] for i in range(len(As_cols))}
        input_dict.update({Qz_cols[i]: [Qz_inputs[i]] for i in range(len(Qz_cols))})
        input_df = pd.DataFrame(input_dict)
        input_df = input_df.fillna(input_df.mean())
        
        predictions = {}
        features_rq1 = As_cols + Qz_cols
        model_rq1 = LinearRegression().fit(df[features_rq1], df["S-I"])
        predictions["S-I"] = round(model_rq1.predict(input_df[features_rq1])[0],2)
        input_df["S-I"] = predictions["S-I"]
        
        features_rq2 = features_rq1 + ["S-I"]
        model_rq2 = LinearRegression().fit(df[features_rq2], df["S-II"])
        predictions["S-II"] = round(model_rq2.predict(input_df[features_rq2])[0],2)
        input_df["S-II"] = predictions["S-II"]
        
        corr_final = df.corr()["Final"].drop("Final").abs()
        best_feature_final = corr_final.idxmax()
        if best_feature_final not in input_df.columns:
            input_df[best_feature_final] = df[best_feature_final].mean()
        model_rq3 = LinearRegression().fit(df[[best_feature_final]], df["Final"])
        predictions["Final"] = round(model_rq3.predict(input_df[[best_feature_final]])[0],2)
        
        st.subheader("Predicted Scores")
        st.write(predictions)