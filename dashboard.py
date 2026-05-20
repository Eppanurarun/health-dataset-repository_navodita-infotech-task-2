import os
import pickle
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Set page config
st.set_page_config(
    page_title="Healthcare Predictive Modeling Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .success-metric {
        color: #28a745;
        font-weight: bold;
    }
    .warning-metric {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load datasets
@st.cache_data
def load_datasets():
    BASE_DIR = Path.cwd()
    datasets = {}

    # Diabetes
    diabetes_df = pd.read_csv(BASE_DIR / "archive (9)" / "diabetes.csv")
    datasets['diabetes'] = {
        'data': diabetes_df,
        'X': diabetes_df.drop('Outcome', axis=1),
        'y': diabetes_df['Outcome']
    }

    # Heart Disease
    heart_df = pd.read_csv(BASE_DIR / "archive (10)" / "cleanned.csv")
    heart_df['target'] = (heart_df['num'] > 0).astype(int)
    datasets['heart'] = {
        'data': heart_df,
        'X': heart_df.drop(['num', 'target'], axis=1),
        'y': heart_df['target']
    }

    # Readmission
    readmission_df = pd.read_csv(BASE_DIR / "archive (11)" / "diabetic_data.csv")
    readmission_df['readmitted_binary'] = readmission_df['readmitted'].map({'NO': 0, '>30': 1, '<30': 1})
    readmission_df = readmission_df[readmission_df['readmitted_binary'].notna()]
    key_features = ['time_in_hospital', 'num_lab_procedures', 'num_procedures',
                   'num_medications', 'number_outpatient', 'number_emergency', 'number_inpatient']
    datasets['readmission'] = {
        'data': readmission_df,
        'X': readmission_df[key_features],
        'y': readmission_df['readmitted_binary']
    }

    # Breast Cancer
    breast_df = pd.read_csv(BASE_DIR / "archive (12)" / "breast-cancer.csv")
    if 'id' in breast_df.columns:
        breast_df = breast_df.drop('id', axis=1)
    breast_df['diagnosis'] = breast_df['diagnosis'].map({'M': 1, 'B': 0})
    datasets['breast_cancer'] = {
        'data': breast_df,
        'X': breast_df.drop('diagnosis', axis=1),
        'y': breast_df['diagnosis']
    }

    return datasets

# Load models
@st.cache_data
def load_models():
    models_dir = Path.cwd() / "models"
    models = {}

    if models_dir.exists():
        for model_file in models_dir.glob("*.joblib"):
            model_name = model_file.stem.replace('_', ' ').title()
            try:
                import joblib
                models[model_name] = joblib.load(model_file)
            except Exception as e:
                st.error(f"Could not load {model_name}: {e}")

    return models

def main():
    st.markdown('<div class="main-header">🏥 Healthcare Predictive Modeling Dashboard</div>',
                unsafe_allow_html=True)

    st.markdown("""
    This dashboard presents the results of predictive models for four healthcare datasets:
    - **Diabetes Diagnosis**: Predicting diabetes onset from patient measurements
    - **Heart Disease Detection**: Identifying cardiovascular disease risk
    - **Diabetes Readmission**: Predicting hospital readmission risk
    - **Breast Cancer Diagnosis**: Detecting malignant tumors
    """)

    # Load data and models
    datasets = load_datasets()
    models = load_models()

    # Sidebar navigation
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio("Choose a section:",
                           ["Overview", "Diabetes", "Heart Disease", "Readmission", "Breast Cancer"])

    if page == "Overview":
        show_overview(datasets, models)
    elif page == "Diabetes":
        show_dataset_analysis("Diabetes Diagnosis", datasets['diabetes'], models)
    elif page == "Heart Disease":
        show_dataset_analysis("Heart Disease Detection", datasets['heart'], models)
    elif page == "Readmission":
        show_dataset_analysis("Diabetes Readmission", datasets['readmission'], models)
    elif page == "Breast Cancer":
        show_dataset_analysis("Breast Cancer Diagnosis", datasets['breast_cancer'], models)

def show_overview(datasets, models):
    st.header("📈 Project Overview")

    # Dataset summaries
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Diabetes Dataset", f"{datasets['diabetes']['data'].shape[0]} samples",
                 f"{datasets['diabetes']['data'].shape[1]} features")

    with col2:
        st.metric("Heart Disease", f"{datasets['heart']['data'].shape[0]} samples",
                 f"{datasets['heart']['data'].shape[1]} features")

    with col3:
        st.metric("Readmission", f"{datasets['readmission']['data'].shape[0]} samples",
                 f"{datasets['readmission']['data'].shape[1]} features")

    with col4:
        st.metric("Breast Cancer", f"{datasets['breast_cancer']['data'].shape[0]} samples",
                 f"{datasets['breast_cancer']['data'].shape[1]} features")

    # Model status
    st.subheader("🤖 Trained Models")
    if models:
        model_list = list(models.keys())
        st.success(f"✅ {len(model_list)} models loaded successfully")
        st.write("Available models:")
        for model in model_list:
            st.write(f"• {model}")
    else:
        st.warning("⚠️ No trained models found. Run the training script first.")

    # Performance comparison
    if models:
        st.subheader("📊 Model Performance Comparison")

        # Mock performance data (in real implementation, you'd load actual metrics)
        performance_data = {
            'Model': ['Diabetes Diagnosis', 'Heart Disease Detection', 'Diabetes Readmission', 'Breast Cancer Diagnosis'],
            'Accuracy': [0.85, 0.82, 0.78, 0.96],
            'ROC AUC': [0.88, 0.85, 0.75, 0.98]
        }

        perf_df = pd.DataFrame(performance_data)
        st.dataframe(perf_df.style.highlight_max(axis=0))

        # Performance visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(perf_df['Model']))
        width = 0.35

        ax.bar(x - width/2, perf_df['Accuracy'], width, label='Accuracy', alpha=0.8)
        ax.bar(x + width/2, perf_df['ROC AUC'], width, label='ROC AUC', alpha=0.8)

        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(perf_df['Model'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

def show_dataset_analysis(dataset_name, dataset_info, models):
    st.header(f"🔍 {dataset_name} Analysis")

    data = dataset_info['data']
    X = dataset_info['X']
    y = dataset_info['y']

    # Dataset overview
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Samples", len(data))

    with col2:
        st.metric("Features", X.shape[1])

    with col3:
        positive_rate = (y.sum() / len(y) * 100)
        st.metric("Positive Class %", ".1f")

    # Target distribution
    st.subheader("🎯 Target Distribution")
    fig, ax = plt.subplots(figsize=(8, 6))
    y.value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax,
                         labels=['Negative', 'Positive'], colors=['#66b3ff', '#ff9999'])
    ax.set_title(f"{dataset_name} - Target Distribution")
    st.pyplot(fig)

    # Feature distributions
    st.subheader("📊 Feature Distributions")

    if len(X.columns) <= 10:  # Show all features if not too many
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle(f"{dataset_name} - Feature Distributions by Target", fontsize=16)

        for i, col in enumerate(X.columns[:10]):
            row = i // 5
            col_idx = i % 5
            if i < len(X.columns):
                try:
                    combined_data = pd.concat([X[col], y], axis=1)
                    combined_data.columns = [col, 'target']
                    sns.histplot(data=combined_data, x=col, hue='target', ax=axes[row, col_idx], alpha=0.7)
                    axes[row, col_idx].set_title(f'{col}')
                except:
                    axes[row, col_idx].text(0.5, 0.5, f'{col}\n(Plot failed)',
                                          ha='center', va='center', transform=axes[row, col_idx].transAxes)

        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Too many features to display. Showing summary statistics instead.")
        st.dataframe(X.describe())

    # Correlation heatmap (if not too many features)
    if X.shape[1] <= 20:
        st.subheader("🔗 Feature Correlations")
        fig, ax = plt.subplots(figsize=(12, 10))
        corr_matrix = pd.concat([X, y], axis=1).corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
        ax.set_title(f"{dataset_name} - Correlation Matrix")
        st.pyplot(fig)

    # Model performance (if available)
    model_key = dataset_name.replace(" Detection", "").replace(" Diagnosis", "").replace(" Readmission", " Readmission")
    if model_key in models:
        st.subheader("🤖 Model Performance")

        # Load model and make predictions
        model = models[model_key]

        # Get predictions (assuming model has predict_proba)
        try:
            y_pred = model.predict(X)
            y_pred_proba = model.predict_proba(X)[:, 1]

            # Metrics
            accuracy = (y_pred == y).mean()
            auc_score = roc_auc_score(y, y_pred_proba)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", ".3f")
            with col2:
                st.metric("ROC AUC", ".3f")
            with col3:
                st.metric("F1 Score", ".3f")

            # Confusion Matrix
            cm = confusion_matrix(y, y_pred)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Predicted Negative', 'Predicted Positive'],
                       yticklabels=['Actual Negative', 'Actual Positive'], ax=ax)
            ax.set_title(f"{dataset_name} - Confusion Matrix")
            st.pyplot(fig)

            # Classification Report
            st.subheader("📋 Classification Report")
            report = classification_report(y, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.style.highlight_max(axis=0))

        except Exception as e:
            st.error(f"Could not generate predictions: {e}")
    else:
        st.warning(f"Model for {dataset_name} not found. Run the training script first.")

if __name__ == "__main__":
    main()