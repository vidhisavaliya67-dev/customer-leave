import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# =========================================================
# PAGE CONFIG
# =========================================================


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "churn_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
THRESHOLD_PATH = BASE_DIR / "threshold.pkl"


# =========================================================
# CUSTOM CSS
# =========================================================


st.markdown("""
<style>
.stApp {
    background: #f4f7fc;
}
[data-testid="stSidebar"] {
    background: #172554;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    color: #172554;
    font-size: 32px;
    font-weight: 800;
}
.subtitle {
    color: #64748b;
    font-size: 15px;
}
.metric-card {
    background: white;
    padding: 20px;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    min-height: 115px;
}
.metric-label {
    color: #64748b;
    font-size: 14px;
}
.metric-value {
    color: #172554;
    font-size: 27px;
    font-weight: 750;
}
div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #2563eb;
    color: white;
    border: 0;
    border-radius: 9px;
    min-height: 44px;
    font-weight: 600;
}
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)




# =========================================================
# LOAD SAVED ARTIFACTS AND DATASET
# =========================================================


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    return model, scaler, threshold




@st.cache_data
def load_raw_data():
    return pd.read_csv(DATA_PATH)




# =========================================================
# NOTEBOOK-MATCHING CLEANING AND PREPROCESSING
# Matches notebook cells:
# TotalCharges -> numeric, blank values -> 0
# drop customerID
# Churn: Yes=1, No=0
# collapse "No ... service" to "No"
# binary encoding
# get_dummies(drop_first=True, dtype=int)
# =========================================================


BINARY_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


BINARY_MAP = {
    "Yes": 1,
    "No": 0,
    "Male": 1,
    "Female": 0
}




def clean_customer_data(raw):
    data = raw.copy()


    # Same cleaning used in the notebook
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )
    data["TotalCharges"] = data["TotalCharges"].fillna(0)


    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])


    data["Churn"] = data["Churn"].map({
        "Yes": 1,
        "No": 0
    })


    # Same category consolidation as notebook
    data = data.replace({
        "No internet service": "No",
        "No phone service": "No"
    })


    return data




def preprocess_features(features):
    data = features.copy()


    # Notebook binary encoding
    for col in BINARY_COLS:
        if col in data.columns:
            data[col] = data[col].map(BINARY_MAP)


    # Notebook one-hot encoding
    data = pd.get_dummies(
        data,
        columns=["InternetService", "Contract", "PaymentMethod"],
        drop_first=True,
        dtype=int
    )


    return data




# =========================================================
# LOAD AND PREPARE PROJECT
# =========================================================


try:
    model, scaler, threshold = load_artifacts()
    raw_df = load_raw_data()


    clean_df = clean_customer_data(raw_df)


    X_raw = clean_df.drop(columns=["Churn"])
    y = clean_df["Churn"].astype(int)


    X = preprocess_features(X_raw)


    # Use the exact feature names/order stored by the fitted scaler.
    # This prevents feature-order mismatch during prediction.
    if hasattr(scaler, "feature_names_in_"):
        feature_columns = list(scaler.feature_names_in_)
    else:
        feature_columns = list(X.columns)


    X = X.reindex(columns=feature_columns, fill_value=0)


    # Same split as notebook: test_size=0.2, random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


    project_loaded = True


except Exception as error:
    project_loaded = False
    st.error(
        "Project files could not be loaded. Check that customer_churn.csv, "
        "churn_model.pkl, scaler.pkl and threshold.pkl are in the same "
        f"folder as app.py.\n\nDetails: {error}"
    )




# =========================================================
# HELPER FUNCTIONS
# =========================================================


def metric_card(label, value, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size:25px">{icon}</div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)




@st.cache_data
def get_model_results(_model, _scaler, _X_test, _y_test):
    # Preserve feature names after scaling to avoid sklearn warning
    scaled_test = _scaler.transform(_X_test)
    scaled_test = pd.DataFrame(
        scaled_test,
        columns=_X_test.columns,
        index=_X_test.index
    )


    probabilities = _model.predict_proba(scaled_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)


    return {
        "accuracy": accuracy_score(_y_test, predictions),
        "precision": precision_score(
            _y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            _y_test, predictions, zero_division=0
        ),
        "f1": f1_score(_y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(_y_test, probabilities),
        "confusion": confusion_matrix(_y_test, predictions)
    }




# =========================================================
# SIDEBAR NAVIGATION
# =========================================================


st.sidebar.markdown("# 👥 ChurnPredict")
st.sidebar.caption("Customer Retention Analytics")
st.sidebar.markdown("---")


page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Data Overview",
        "EDA Analysis",
        "Model Performance",
        "Predict Churn"
    ]
)


st.sidebar.markdown("---")
st.sidebar.markdown("### Project Information")
st.sidebar.write("📊 Customer Churn Prediction")
st.sidebar.write("🤖 Tuned Logistic Regression")
st.sidebar.write("🎯 Binary Classification")
st.sidebar.markdown("---")
st.sidebar.caption("Built with Python & Streamlit")




# =========================================================
# DASHBOARD
# =========================================================


if project_loaded and page == "Dashboard":
    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Customer Churn Prediction | Customer Analytics</div>',
        unsafe_allow_html=True
    )
    st.write("")


    total_customers = len(clean_df)
    churned_customers = int(clean_df["Churn"].sum())
    active_customers = total_customers - churned_customers
    churn_rate = churned_customers / total_customers * 100


    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Customers", f"{total_customers:,}", "👥")
    with c2:
        metric_card("Churned Customers", f"{churned_customers:,}", "📉")
    with c3:
        metric_card("Active Customers", f"{active_customers:,}", "✅")
    with c4:
        metric_card("Churn Rate", f"{churn_rate:.2f}%", "📊")


    st.write("")
    left, right = st.columns(2)


    with left:
        st.markdown("### Customer Churn Distribution")
        churn_counts = clean_df["Churn"].map({
            0: "Stayed",
            1: "Churned"
        }).value_counts()


        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            churn_counts.values,
            labels=churn_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#2563eb", "#f97316"]
        )
        ax.set_title("Stayed vs Churned")
        st.pyplot(fig)
        plt.close(fig)


    with right:
        st.markdown("### Churn Rate by Contract")
        contract_rate = clean_df.groupby("Contract")["Churn"].mean() * 100


        fig, ax = plt.subplots(figsize=(6, 4))
        contract_rate.plot(kind="bar", color="#6366f1", ax=ax)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel("Contract")
        ax.set_title("Contract-wise Churn Rate")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


    st.markdown("### Project Overview")
    st.markdown("""
    <div class="metric-card">
        <h3>Customer Churn Prediction</h3>
        <p>This Machine Learning project predicts whether a customer
        is likely to leave a company's service or continue using it.</p>
        <b>Project Workflow</b>
        <ul>
            <li>Data Collection and Cleaning</li>
            <li>Exploratory Data Analysis (EDA)</li>
            <li>Feature Encoding and Scaling</li>
            <li>Logistic Regression, Random Forest and XGBoost</li>
            <li>Hyperparameter Tuning</li>
            <li>Threshold Tuning</li>
            <li>Customer Churn Prediction</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)




# =========================================================
# DATA OVERVIEW
# =========================================================


elif project_loaded and page == "Data Overview":
    st.markdown(
        '<div class="main-title">📁 Data Overview</div>',
        unsafe_allow_html=True
    )


    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total Rows", f"{len(raw_df):,}", "📊")
    with c2:
        metric_card("Total Columns", f"{len(raw_df.columns)}", "📑")
    with c3:
        metric_card(
            "Missing Values After Cleaning",
            f"{int(clean_df.isna().sum().sum())}",
            "⚠️"
        )


    st.markdown("### Dataset Preview")
    st.dataframe(clean_df.head(10), width="stretch")


    st.markdown("### Dataset Information")
    info = pd.DataFrame({
        "Column": clean_df.columns,
        "Data Type": clean_df.dtypes.astype(str).values,
        "Missing Values": clean_df.isna().sum().values
    })
    st.dataframe(info, width="stretch", hide_index=True)


    st.markdown("### Statistical Summary")
    st.dataframe(
        clean_df.describe(include="all").T,
        width="stretch"
    )




# =========================================================
# EDA ANALYSIS
# =========================================================


elif project_loaded and page == "EDA Analysis":
    st.markdown(
        '<div class="main-title">📊 Exploratory Data Analysis</div>',
        unsafe_allow_html=True
    )


    left, right = st.columns(2)


    with left:
        st.markdown("### Churn by Tenure Group")


        bins = [0, 12, 24, 36, 48, 60, 72]
        labels = [
            "0-12 Months",
            "13-24 Months",
            "25-36 Months",
            "37-48 Months",
            "49-60 Months",
            "61-72 Months"
        ]


        tenure_group = pd.cut(
            clean_df["tenure"],
            bins=bins,
            labels=labels,
            include_lowest=True
        )


        tenure_rate = (
            clean_df.groupby(tenure_group, observed=False)["Churn"].mean()
            * 100
        )


        fig, ax = plt.subplots(figsize=(6, 4))
        tenure_rate.plot(kind="bar", color="#2563eb", ax=ax)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel("Tenure")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


    with right:
        st.markdown("### Monthly Charges vs Churn")


        plot_df = clean_df.copy()
        plot_df["Churn Label"] = plot_df["Churn"].map({
            0: "Stayed",
            1: "Churned"
        })


        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=plot_df,
            x="Churn Label",
            y="MonthlyCharges",
            hue="Churn Label",
            legend=False,
            ax=ax
        )
        ax.set_xlabel("Customer Status")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


    st.markdown("### Churn Rate by Contract")
    contract_rate = clean_df.groupby("Contract")["Churn"].mean() * 100
    st.bar_chart(contract_rate)


    st.markdown("### Churn Rate by Internet Service")
    internet_rate = clean_df.groupby("InternetService")["Churn"].mean() * 100
    st.bar_chart(internet_rate)


    st.markdown("### Churn Rate by Tech Support")
    support_rate = clean_df.groupby("TechSupport")["Churn"].mean() * 100
    st.bar_chart(support_rate)


    st.markdown("### Numeric Feature Correlation")
    # Explicit numeric conversion avoids the blank-string conversion error.
    numeric_data = clean_df[
        ["tenure", "MonthlyCharges", "TotalCharges"]
    ].apply(pd.to_numeric, errors="coerce").fillna(0)


    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".2f",
        ax=ax
    )
    ax.set_title("Numeric Feature Correlations")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)




# =========================================================
# MODEL PERFORMANCE
# =========================================================


elif project_loaded and page == "Model Performance":
    st.markdown(
        '<div class="main-title">🎯 Model Performance</div>',
        unsafe_allow_html=True
    )


    results = get_model_results(model, scaler, X_test, y_test)


    st.markdown("### Tuned Logistic Regression — Test Results")


    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Accuracy", f"{results['accuracy']:.3f}", "🎯")
    with c2:
        metric_card("Precision", f"{results['precision']:.3f}", "📌")
    with c3:
        metric_card("Recall", f"{results['recall']:.3f}", "📈")
    with c4:
        metric_card("ROC-AUC", f"{results['roc_auc']:.3f}", "⭐")


    st.markdown("### Evaluation Metrics")
    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        "Score": [
            results["accuracy"],
            results["precision"],
            results["recall"],
            results["f1"],
            results["roc_auc"]
        ]
    })
    st.dataframe(metrics_df, width="stretch", hide_index=True)


    st.markdown("### Confusion Matrix")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        results["confusion"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stayed", "Churned"],
        yticklabels=["Stayed", "Churned"],
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


    st.info(
        f"Saved model: Tuned Logistic Regression | "
        f"Decision threshold: {threshold:.2f}"
    )




# =========================================================
# PREDICT CHURN
# =========================================================


elif project_loaded and page == "Predict Churn":
    st.markdown(
        '<div class="main-title">🔮 Predict Customer Churn</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Enter customer details to estimate churn probability.</div>',
        unsafe_allow_html=True
    )


    with st.form("customer_prediction_form"):
        st.markdown("### 👤 Customer Information")
        c1, c2, c3 = st.columns(3)


        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
        with c2:
            senior = st.selectbox("Senior Citizen", [0, 1])
        with c3:
            partner = st.selectbox("Partner", ["Yes", "No"])


        c1, c2, c3 = st.columns(3)
        with c1:
            dependents = st.selectbox("Dependents", ["Yes", "No"])
        with c2:
            tenure = st.slider("Tenure (Months)", 0, 72, 12)
        with c3:
            phone = st.selectbox("Phone Service", ["Yes", "No"])


        st.markdown("### 📡 Internet and Services")
        c1, c2, c3 = st.columns(3)
        with c1:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
        with c2:
            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )
        with c3:
            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )


        c1, c2, c3 = st.columns(3)
        with c1:
            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )
        with c2:
            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )
        with c3:
            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )


        c1, c2, c3 = st.columns(3)
        with c1:
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )
        with c2:
            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )
        with c3:
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])


        st.markdown("### 💳 Contract and Billing")
        c1, c2, c3 = st.columns(3)
        with c1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
        with c2:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
        with c3:
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0
            )


        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=10.0
        )


        submitted = st.form_submit_button(
            "🔮 Predict Customer Churn",
            width="stretch"
        )


    if submitted:
        try:
            customer = pd.DataFrame([{
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": backup,
                "DeviceProtection": protection,
                "TechSupport": support,
                "StreamingTV": tv,
                "StreamingMovies": movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }])


            # Apply the exact notebook preprocessing
            customer = customer.replace({
                "No internet service": "No",
                "No phone service": "No"
            })


            customer_processed = preprocess_features(customer)


            # Match exact training feature columns and their order
            customer_processed = customer_processed.reindex(
                columns=feature_columns,
                fill_value=0
            )


            # Scale and restore feature names for sklearn
            customer_scaled = scaler.transform(customer_processed)
            customer_scaled = pd.DataFrame(
                customer_scaled,
                columns=feature_columns
            )


            churn_probability = model.predict_proba(
                customer_scaled
            )[0, 1]


            churn_prediction = int(
                churn_probability >= threshold
            )


            st.markdown("### 📊 Prediction Result")


            c1, c2 = st.columns(2)
            with c1:
                st.metric(
                    "Churn Probability",
                    f"{churn_probability * 100:.2f}%"
                )
            with c2:
                st.metric(
                    "Decision Threshold",
                    f"{threshold * 100:.0f}%"
                )


            st.progress(float(churn_probability))


            if churn_prediction == 1:
                st.error("⚠️ This customer is predicted to CHURN.")
                st.markdown("""
                **Suggested Retention Actions**
                - Offer a suitable discount or loyalty benefit.
                - Contact the customer to understand their concerns.
                - Explain available long-term contract benefits.
                - Improve support and follow-up.
                """)
            else:
                st.success("✅ This customer is predicted to STAY.")
                st.markdown("""
                **Suggested Actions**
                - Continue providing reliable service.
                - Maintain customer satisfaction.
                - Offer relevant loyalty benefits.
                - Monitor customer engagement.
                """)


            st.caption(
                "Prediction generated by the saved tuned Logistic Regression model."
            )


        except Exception as error:
            st.error(f"Prediction Error: {error}")




# =========================================================
# FOOTER
# =========================================================


st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#64748b; padding:12px;">
    👥 <b>Customer Churn Prediction</b><br>
    Machine Learning Project | Built with Python & Streamlit
</div>
""", unsafe_allow_html=True)