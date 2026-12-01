import subprocess
import sys
subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "scikit-learn", "lime", "matplotlib", "numpy"])

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from lime.lime_tabular import LimeTabularExplainer
print("===== EXPLAINABLE AI USING LIME =====")
data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names
class_names = data.target_names
print("\nDataset Loaded Successfully")
print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42,stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train_scaled, y_train)
print("\nModel Trained Successfully")
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)
sample_index = 0
sample = X_test_scaled[sample_index]
prediction = int(model.predict([sample])[0])
probabilities = model.predict_proba([sample])[0]
print("\n===== PREDICTION =====")
print("Predicted Class:", class_names[prediction])
print("\nPrediction Probabilities:")
for name, probability in zip(class_names, probabilities):
    print(
        name,
        ":",
        round(probability * 100, 2),
        "%"
    )
explainer = LimeTabularExplainer(
    training_data=X_train_scaled,
    feature_names=feature_names,
    class_names=class_names,
    mode="classification",
    discretize_continuous=True
)
print("\n===== GENERATING LIME EXPLANATION =====")
explanation = explainer.explain_instance(
    data_row=sample,
    predict_fn=model.predict_proba,
    labels=(prediction,),
    num_features=10,
    num_samples=5000
)
print("\n===== LIME EXPLANATION =====")
lime_features = explanation.as_list(
    label=prediction
)
for feature, weight in lime_features:
    print(
        feature,
        ":",
        round(weight, 4)
    )
fig = explanation.as_pyplot_figure(
    label=prediction
)
plt.title("LIME Explanation of Model Prediction")
plt.tight_layout()
plt.show()
print("\n===== PROJECT COMPLETED =====")
print("Machine Learning Model: Random Forest")
print("Explainable AI Technique: LIME")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("Prediction:", class_names[prediction])
print("\nLIME explanation generated successfully.")
