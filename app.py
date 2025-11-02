import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="k-NN Breast Cancer Demo",
                   page_icon="🧪", layout="centered")
st.title(" k-NN Breast Cancer Classifier")

# Load & one-split train (same logic you used in Colab)
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = list(data.feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

k = st.sidebar.slider("k (neighbors)", min_value=1,
                      max_value=25, value=5, step=2)
knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)

# Reference accuracy
y_pred = knn.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.caption(f"Test accuracy (k={k}): **{acc:.3f}**")

# Input form for all 30 features
st.subheader("Enter feature values")
mins = X_train.min(axis=0)
maxs = X_train.max(axis=0)
means = X_train.mean(axis=0)

with st.form("predict_form"):
    cols = st.columns(3)
    user_vals = []
    for i, name in enumerate(feature_names):
        with cols[i % 3]:
            step = float((maxs[i] - mins[i]) / 100 or 0.001)
            val = st.number_input(
                name, value=float(means[i]),
                min_value=float(mins[i]), max_value=float(maxs[i]),
                step=step, format="%.5f", key=f"f_{i}"
            )
            user_vals.append(val)
    submitted = st.form_submit_button("Predict")

if submitted:
    x_user = np.array(user_vals, dtype=float).reshape(1, -1)
    pred = knn.predict(x_user)[0]
    proba = knn.predict_proba(x_user)[0]  # [P(class 0), P(class 1)]
    label_map = {0: "malignant (0)", 1: "benign (1)"}
    st.success(f"**Prediction:** {label_map[pred]}")
    st.write(
        f"Probabilities → malignant(0): `{proba[0]:.3f}`, benign(1): `{proba[1]:.3f}`")
    st.caption("⚠️ Demo on a public dataset — not for medical use.")

with st.expander("Confusion matrix on test set"):
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=["true malignant(0)", "true benign(1)"],
                         columns=["pred malignant(0)", "pred benign(1)"])
    st.dataframe(cm_df)
