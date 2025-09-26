import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ================================
# Streamlit App
# ================================
st.title("Decision Tree Classification App 🌳")

# Upload dataset
uploaded_file = st.file_uploader("Upload dataset (Excel/CSV)", type=["xlsx", "csv"])
if uploaded_file:
    # Baca dataset
    if uploaded_file.name.endswith("csv"):
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_excel(uploaded_file)

    st.subheader("Data Awal")
    st.write(data.head())

    # ================================
    # Preprocessing
    # ================================
    # Tentukan target (kolom terakhir dianggap sebagai target)
    target_col = data.columns[-1]

    # Fitur (X) dan Target (y)
    X = data.drop(columns=[target_col])
    y = data[target_col]

    # Encode kolom kategorikal jadi angka
    le = LabelEncoder()
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = le.fit_transform(X[col].astype(str))

    if y.dtype == 'object':
        y = le.fit_transform(y.astype(str))

    st.subheader("Data Setelah Preprocessing")
    st.write(X.head())

    # ================================
    # Train-Test Split
    # ================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ================================
    # Decision Tree Model
    # ================================
    model = DecisionTreeClassifier(random_state=0)
    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # ================================
    # Evaluasi Model
    # ================================
    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    st.subheader("Akurasi Model")
    st.write(f"Akurasi: **{acc}%**")

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    st.write(cm)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)

    # ================================
    # Visualisasi Decision Tree
    # ================================
    st.subheader("Visualisasi Decision Tree")
    fig, ax = plt.subplots(figsize=(15, 8))
    plot_tree(
        model,
        filled=True,
        feature_names=X.columns,
        class_names=[str(c) for c in set(y)],
        ax=ax
    )
    st.pyplot(fig)

    # ================================
    # Prediksi Input Manual
    # ================================
    st.subheader("Prediksi Input Manual")
    input_data = []
    for col in X.columns:
        val = st.number_input(f"Masukkan nilai untuk {col}", step=1)
        input_data.append(val)

    if st.button("Prediksi"):
        pred = model.predict([input_data])
        st.success(f"Hasil Prediksi: {pred[0]}")
