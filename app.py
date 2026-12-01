
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from lime.lime_tabular import LimeTabularExplainer


# Page configuration
st.set_page_config(
    page_title="Explainable AI Using LIME",
    page_icon="🧠",
    layout="wide"
)


# Load dataset and train model
@st.cache_resource
def train_model():

    data = load_breast_cancer()

    X = data.data
    y = data.target

    feature_names = data.feature_names
    class_names = data.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)

    explainer = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True
    )

    return (
        data,
        model,
        scaler,
        X_test_scaled,
        y_test,
        y_pred,
        accuracy,
        explainer,
        class_names
    )


(
    data,
    model,
    scaler,
    X_test_scaled,
    y_test,
    y_pred,
    accuracy,
    explainer,
    class_names
) = train_model()


# Header
st.title("🧠 Explainable AI Using LIME")

st.write(
    "Understand Machine Learning predictions "
    "using Random Forest and LIME."
)

st.info(
    "Educational demonstration only. "
    "This application is not intended for medical diagnosis."
)

st.divider()


# Dataset information
st.subheader("📊 Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", data.data.shape[0])
col2.metric("Total Features", data.data.shape[1])
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()


# Model information
st.subheader("🤖 Machine Learning Model")

st.write("**Algorithm:** Random Forest Classifier")
st.write("**Number of Estimators:** 100")
st.write("**Data Splitting:** 80% Training and 20% Testing")
st.write("**Feature Scaling:** StandardScaler")
st.write("**Explainable AI Technique:** LIME")

st.divider()


# Model evaluation
st.subheader("📈 Model Evaluation")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        "Testing Records",
        len(y_test)
    )

with st.expander("View Classification Report"):
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    st.code(report)

st.divider()


# Prediction
st.subheader("🔍 Prediction")

st.write(
    "Select a test dataset record to view its prediction."
)

sample_index = st.selectbox(
    "Select Sample Index",
    options=list(range(len(X_test_scaled))),
    index=0
)

sample = X_test_scaled[sample_index]

prediction = int(model.predict([sample])[0])

probabilities = model.predict_proba([sample])[0]

st.subheader("Prediction Result")

st.success(
    f"Predicted Class: {class_names[prediction].title()}"
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        class_names[0].title() + " Probability",
        f"{probabilities[0] * 100:.2f}%"
    )

with col2:
    st.metric(
        class_names[1].title() + " Probability",
        f"{probabilities[1] * 100:.2f}%"
    )

st.divider()


# LIME explanation
st.subheader("💡 LIME Explanation")

st.write(
    "LIME explains which features influenced "
    "the selected model prediction."
)

if st.button("Generate LIME Explanation"):

    with st.spinner("Generating explanation..."):

        explanation = explainer.explain_instance(
            data_row=sample,
            predict_fn=model.predict_proba,
            labels=(prediction,),
            num_features=10,
            num_samples=5000
        )

        lime_features = explanation.as_list(
            label=prediction
        )

        st.subheader("Important Features")

        for feature, weight in lime_features:
            st.write(
                f"**{feature}** : {weight:.4f}"
            )

        st.subheader("LIME Visualization")

        fig = explanation.as_pyplot_figure(
            label=prediction
        )

        plt.title("LIME Explanation of Model Prediction")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.success("LIME explanation generated successfully!")


st.divider()


# Footer
st.subheader("Project Summary")

st.write("Machine Learning Model: Random Forest")
st.write("Explainable AI Technique: LIME")
st.write("Dataset: Breast Cancer Wisconsin Dataset")
st.write(f"Model Accuracy: {accuracy * 100:.2f}%")

st.caption(
    "Explainable AI Using LIME | Python | Scikit-learn | Streamlit"
)
