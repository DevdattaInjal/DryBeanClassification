
import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Dry Bean Classification Lab",
    page_icon="🌱",
    layout="wide"
)


# --------------------------------------------------
# Application title
# --------------------------------------------------

st.title("🌱 Dry Bean Classification Lab")

st.write(
    "Compare five machine learning classification models "
    "on the Dry Bean dataset."
)

st.info(
    "Upload the test CSV containing the 16 input features "
    "and the true Class column to evaluate a selected model."
)


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

MODEL_FILES = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "kNN": "model/knn.pkl",
    "Naive Bayes": "model/naive_bayes.pkl",
    "Random Forest": "model/random_forest.pkl"
}

FEATURE_FILE = "model/feature_names.pkl"


# --------------------------------------------------
# Load feature names
# --------------------------------------------------

@st.cache_resource
def load_feature_names():
    return joblib.load(FEATURE_FILE)


# --------------------------------------------------
# Load selected model
# --------------------------------------------------

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Model Configuration")

selected_model = st.sidebar.selectbox(
    "Select Classification Model",
    list(MODEL_FILES.keys())
)

st.sidebar.write(
    "Selected model:",
    f"**{selected_model}**"
)


# --------------------------------------------------
# File upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Test Dataset (CSV)",
    type=["csv"]
)


# --------------------------------------------------
# Main application
# --------------------------------------------------

if uploaded_file is None:

    st.warning(
        "Please upload the test_data.csv file to begin evaluation."
    )

else:

    try:

        test_data = pd.read_csv(uploaded_file)

        st.success(
            f"Dataset uploaded successfully: "
            f"{test_data.shape[0]} rows × {test_data.shape[1]} columns"
        )

        # ------------------------------------------
        # Validate target column
        # ------------------------------------------

        if "Class" not in test_data.columns:

            st.error(
                "The uploaded CSV must contain a 'Class' column."
            )
            st.stop()

        # ------------------------------------------
        # Load expected features
        # ------------------------------------------

        expected_features = load_feature_names()

        missing_features = [
            feature
            for feature in expected_features
            if feature not in test_data.columns
        ]

        if missing_features:

            st.error(
                "The uploaded CSV is missing the following "
                f"required features: {missing_features}"
            )
            st.stop()

        # ------------------------------------------
        # Prepare test data
        # ------------------------------------------

        X_uploaded = test_data[expected_features]
        y_uploaded = test_data["Class"]

        # ------------------------------------------
        # Load selected model
        # ------------------------------------------

        model_path = MODEL_FILES[selected_model]
        model = load_model(model_path)

        # ------------------------------------------
        # Generate predictions
        # ------------------------------------------

        predictions = model.predict(X_uploaded)
        probabilities = model.predict_proba(X_uploaded)

        # ------------------------------------------
        # Calculate evaluation metrics
        # ------------------------------------------

        accuracy = accuracy_score(
            y_uploaded,
            predictions
        )

        auc = roc_auc_score(
            y_uploaded,
            probabilities,
            multi_class="ovr",
            average="weighted",
            labels=model.classes_
        )

        precision = precision_score(
            y_uploaded,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_uploaded,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_uploaded,
            predictions,
            average="weighted",
            zero_division=0
        )

        mcc = matthews_corrcoef(
            y_uploaded,
            predictions
        )

        # ------------------------------------------
        # Display metrics
        # ------------------------------------------

        st.subheader(
            f"Evaluation Results — {selected_model}"
        )

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col4, metric_col5, metric_col6 = st.columns(3)

        metric_col1.metric(
            "Accuracy",
            f"{accuracy:.4f}"
        )

        metric_col2.metric(
            "AUC",
            f"{auc:.4f}"
        )

        metric_col3.metric(
            "Precision",
            f"{precision:.4f}"
        )

        metric_col4.metric(
            "Recall",
            f"{recall:.4f}"
        )

        metric_col5.metric(
            "F1 Score",
            f"{f1:.4f}"
        )

        metric_col6.metric(
            "MCC",
            f"{mcc:.4f}"
        )

        # ------------------------------------------
        # Confusion matrix
        # ------------------------------------------

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            y_uploaded,
            predictions,
            labels=model.classes_
        )

        fig, ax = plt.subplots(
            figsize=(9, 7)
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=model.classes_,
            yticklabels=model.classes_,
            ax=ax
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title(
            f"Confusion Matrix — {selected_model}"
        )

        st.pyplot(fig)

        # ------------------------------------------
        # Classification report
        # ------------------------------------------

        st.subheader("Classification Report")

        report = classification_report(
            y_uploaded,
            predictions,
            zero_division=0,
            output_dict=True
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(4),
            use_container_width=True
        )

        # ------------------------------------------
        # Model Comparison
        # ------------------------------------------

        st.subheader("Model Comparison")

        comparison_results = []

        for model_name, model_path in MODEL_FILES.items():

            comparison_model = load_model(model_path)

            comparison_predictions = comparison_model.predict(
                X_uploaded
            )

            comparison_probabilities = comparison_model.predict_proba(
                X_uploaded
            )

            comparison_accuracy = accuracy_score(
                y_uploaded,
                comparison_predictions
            )

            comparison_auc = roc_auc_score(
                y_uploaded,
                comparison_probabilities,
                multi_class="ovr",
                average="weighted",
                labels=comparison_model.classes_
            )

            comparison_precision = precision_score(
                y_uploaded,
                comparison_predictions,
                average="weighted",
                zero_division=0
            )

            comparison_recall = recall_score(
                y_uploaded,
                comparison_predictions,
                average="weighted",
                zero_division=0
            )

            comparison_f1 = f1_score(
                y_uploaded,
                comparison_predictions,
                average="weighted",
                zero_division=0
            )

            comparison_mcc = matthews_corrcoef(
                y_uploaded,
                comparison_predictions
            )

            comparison_results.append({
                "Model": model_name,
                "Accuracy": comparison_accuracy,
                "AUC": comparison_auc,
                "Precision": comparison_precision,
                "Recall": comparison_recall,
                "F1 Score": comparison_f1,
                "MCC": comparison_mcc
            })

        comparison_df = pd.DataFrame(
            comparison_results
        )

        st.dataframe(
            comparison_df.style.format({
                "Accuracy": "{:.4f}",
                "AUC": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1 Score": "{:.4f}",
                "MCC": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # Highlight the best model based on F1 Score

        best_model = comparison_df.loc[
            comparison_df["F1 Score"].idxmax(),
            "Model"
        ]

        st.success(
            f"Best performing model based on F1 Score: "
            f"**{best_model}**"
        )

        # ------------------------------------------
        # Dataset preview
        # ------------------------------------------

        with st.expander("View Uploaded Dataset"):

            st.dataframe(
                test_data.head(20),
                use_container_width=True
            )

    except Exception as error:

        st.error(
            f"Unable to process the uploaded file: {error}"
        )
