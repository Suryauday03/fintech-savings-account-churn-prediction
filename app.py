from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# -----------------------------------------------------------------------------
# Application configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FinTech Customer Churn | Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DATA_DIR = PROJECT_ROOT / "outputs" / "model_data"
MODELS_DIR = PROJECT_ROOT / "models"
FINAL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_evaluation"
RISK_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "customer_risk"
RISK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_NAME = "fintech_churn_db"
TABLE_NAME = "customers"
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 3306
DEFAULT_USER = "root"
LOW_MEDIUM_BOUNDARY = 0.50
SPECIAL_LOGIN_MARKER = 999

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
      [data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 14px 16px;
        border-radius: 12px;
      }
      .small-muted {color: #7b8492; font-size: 0.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Model and database helpers
# -----------------------------------------------------------------------------
def safe_model_filename(model_name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", model_name.strip().lower()).strip("_")
    if not normalized:
        raise ValueError("The selected model name is empty or invalid.")
    return f"{normalized}.joblib"


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict[str, Any]:
    """Load the exact preprocessing and model artifacts created by notebooks 04–06."""
    preprocessor_path = MODEL_DATA_DIR / "preprocessor.joblib"
    feature_config_path = MODEL_DATA_DIR / "feature_config.json"
    selected_config_path = FINAL_OUTPUT_DIR / "selected_model_configuration.json"

    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in [preprocessor_path, feature_config_path, selected_config_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts: " + ", ".join(missing)
            + ". Run notebooks 04, 05 and 06 before starting Streamlit."
        )

    with feature_config_path.open("r", encoding="utf-8") as f:
        feature_config = json.load(f)
    with selected_config_path.open("r", encoding="utf-8") as f:
        selected_config = json.load(f)

    model_name = str(selected_config["selected_model"])
    model_path = MODELS_DIR / safe_model_filename(model_name)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Selected model file was not found: {model_path.relative_to(PROJECT_ROOT)}. "
            "Run notebook 05 and confirm the selected model artifact is present."
        )

    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    feature_columns = feature_config.get("included_features", [])
    if not feature_columns:
        raise ValueError("feature_config.json does not contain included_features.")

    threshold = float(selected_config["selected_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid model threshold in configuration: {threshold}")
    if threshold <= LOW_MEDIUM_BOUNDARY:
        raise ValueError(
            "The selected high-risk threshold must be greater than 0.50 "
            "for the project's Low/Medium/High risk bands."
        )

    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "selected_config": selected_config,
        "model_name": model_name,
        "threshold": threshold,
    }


@st.cache_resource(show_spinner=False)
def get_engine(host: str, port: int, username: str, password: str, database: str):
    url = URL.create(
        drivername="mysql+pymysql",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
    )
    return create_engine(url, pool_pre_ping=True, pool_recycle=3600, connect_args={"connect_timeout": 10})


@st.cache_data(ttl=90, show_spinner=False)
def load_customers(_engine) -> pd.DataFrame:
    with _engine.connect() as connection:
        return pd.read_sql(text(f"SELECT * FROM `{TABLE_NAME}`"), connection)


def assign_risk_category(scores: pd.Series | np.ndarray, high_threshold: float) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    return np.where(
        values >= high_threshold,
        "High",
        np.where(values >= LOW_MEDIUM_BOUNDARY, "Medium", "Low"),
    )


def model_input_frame(raw_data: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    missing = sorted(set(feature_columns) - set(raw_data.columns))
    if missing:
        raise ValueError(f"Customer data is missing required model features: {missing}")

    features = raw_data.loc[:, feature_columns].copy()
    if "days_since_last_login" in features.columns:
        # Notebook 04 treated 999 as a special missing-value marker during training.
        features.loc[
            pd.to_numeric(features["days_since_last_login"], errors="coerce").eq(SPECIAL_LOGIN_MARKER),
            "days_since_last_login",
        ] = np.nan
    return features


def score_customer_frame(
    customer_data: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    if "customer_id" not in customer_data.columns:
        raise ValueError("Customer table must contain customer_id.")
    if customer_data["customer_id"].isna().any() or customer_data["customer_id"].duplicated().any():
        raise ValueError("Customer IDs are missing or duplicated; scoring was stopped.")

    features = model_input_frame(customer_data, bundle["feature_columns"])
    transformed = bundle["preprocessor"].transform(features)
    scores = bundle["model"].predict_proba(transformed)[:, 1]
    if not np.isfinite(scores).all() or not np.logical_and(scores >= 0, scores <= 1).all():
        raise ValueError("The model returned invalid churn scores.")

    result = customer_data.copy()
    result["predicted_churn_score"] = scores
    result["predicted_churn_90d"] = (scores >= bundle["threshold"]).astype("int8")
    result["risk_category"] = assign_risk_category(scores, bundle["threshold"])
    return result


def csv_bytes(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8-sig")


def risk_summary(data: pd.DataFrame) -> pd.DataFrame:
    order = ["High", "Medium", "Low"]
    summary = (
        data.groupby("risk_category", observed=False)
        .agg(
            customer_count=("customer_id", "count"),
            average_model_score=("predicted_churn_score", "mean"),
            predicted_churn_customers=("predicted_churn_90d", "sum"),
        )
        .reindex(order)
        .fillna(0)
        .reset_index()
    )
    summary["customer_percentage"] = summary["customer_count"] / max(len(data), 1) * 100
    summary["average_model_score_percentage"] = summary["average_model_score"] * 100
    return summary


# -----------------------------------------------------------------------------
# Sidebar: database connection
# -----------------------------------------------------------------------------
st.sidebar.title("🏦 FinTech Churn")
st.sidebar.caption("Savings Account Dormancy & Customer Risk")
st.sidebar.divider()
st.sidebar.subheader("MySQL connection")

with st.sidebar.form("mysql_connection_form"):
    db_host = st.text_input("Host", value=DEFAULT_HOST)
    db_port = st.number_input("Port", min_value=1, max_value=65535, value=DEFAULT_PORT, step=1)
    db_user = st.text_input("Username", value=DEFAULT_USER)
    db_password = st.text_input("Password", type="password", help="Used only for this Streamlit session; do not share it.")
    submitted = st.form_submit_button("Connect to database", use_container_width=True)

if submitted:
    if not db_password:
        st.sidebar.error("Enter your MySQL password.")
    else:
        try:
            candidate_engine = get_engine(db_host.strip(), int(db_port), db_user.strip(), db_password, DATABASE_NAME)
            with candidate_engine.connect() as connection:
                record_count = connection.execute(text(f"SELECT COUNT(*) FROM `{TABLE_NAME}`")).scalar_one()
            st.session_state["db_config"] = {
                "host": db_host.strip(),
                "port": int(db_port),
                "username": db_user.strip(),
                "password": db_password,
                "database": DATABASE_NAME,
            }
            st.session_state["db_connected"] = True
            st.session_state["db_record_count"] = int(record_count)
            st.sidebar.success(f"Connected. {record_count:,} customer records found.")
        except Exception as exc:
            st.session_state["db_connected"] = False
            st.sidebar.error("Database connection failed. Check MySQL service, credentials, database and table.")
            st.sidebar.caption(str(exc))

if st.session_state.get("db_connected"):
    st.sidebar.success("Connected to fintech_churn_db")
    st.sidebar.caption(f"Rows in customers: {st.session_state.get('db_record_count', 0):,}")
    if st.sidebar.button("Disconnect", use_container_width=True):
        st.session_state.pop("db_config", None)
        st.session_state["db_connected"] = False
        st.session_state.pop("scored_customers", None)
        st.rerun()
else:
    st.sidebar.info("Connect to MySQL to load customer data and use the dashboard.")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Predict a Customer", "Customer Risk Scoring", "Customer Explorer", "Model Information"],
)


# -----------------------------------------------------------------------------
# Load model artifacts once
# -----------------------------------------------------------------------------
try:
    bundle = load_model_bundle()
    model_ready = True
except Exception as exc:
    bundle = None
    model_ready = False
    st.error("The trained model artifacts could not be loaded.")
    st.warning(str(exc))


# -----------------------------------------------------------------------------
# Load database customer records when connected
# -----------------------------------------------------------------------------
customer_df: pd.DataFrame | None = None
engine = None
if st.session_state.get("db_connected") and st.session_state.get("db_config"):
    try:
        cfg = st.session_state["db_config"]
        engine = get_engine(cfg["host"], cfg["port"], cfg["username"], cfg["password"], cfg["database"])
        with st.spinner("Loading customer records from MySQL..."):
            customer_df = load_customers(engine)
    except Exception as exc:
        st.error("Unable to read customer records from MySQL.")
        st.exception(exc)


# -----------------------------------------------------------------------------
# Page: Overview
# -----------------------------------------------------------------------------
if page == "Overview":
    st.title("Customer Churn Risk Dashboard")
    st.caption("Historical customer analytics and machine-learning risk insights.")

    if customer_df is None:
        st.info("Connect to your MySQL database using the sidebar to view the dashboard.")
    else:
        total_customers = len(customer_df)
        actual_churned = int(pd.to_numeric(customer_df["churn_90d"], errors="coerce").fillna(0).sum())
        historical_rate = actual_churned / total_customers * 100 if total_customers else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total customers", f"{total_customers:,}")
        c2.metric("Historical churn labels", f"{actual_churned:,}")
        c3.metric("Historical churn rate", f"{historical_rate:.2f}%")
        c4.metric("Model", bundle["model_name"] if model_ready else "Not loaded")

        st.subheader("Historical churn distribution")
        actual_dist = (
            customer_df["churn_90d"].value_counts().reindex([0, 1], fill_value=0)
            .rename(index={0: "No churn", 1: "Churn"})
            .rename("Customers")
        )
        left, right = st.columns([1, 1])
        with left:
            st.bar_chart(actual_dist)
        with right:
            st.dataframe(
                pd.DataFrame({"Customer status": actual_dist.index, "Customers": actual_dist.values}),
                hide_index=True,
                use_container_width=True,
            )
            st.caption("These are historical labels supplied in the dataset, not model predictions.")

        st.subheader("Historical churn by region")
        if "region" in customer_df.columns:
            by_region = (
                customer_df.groupby("region", dropna=False)
                .agg(customers=("customer_id", "count"), churned=("churn_90d", "sum"))
            )
            by_region["historical_churn_rate_%"] = (by_region["churned"] / by_region["customers"] * 100).round(2)
            st.dataframe(by_region.reset_index(), hide_index=True, use_container_width=True)

        st.info("Use **Customer Risk Scoring** to score all imported customer records with the trained model.")


# -----------------------------------------------------------------------------
# Page: Predict an individual customer
# -----------------------------------------------------------------------------
elif page == "Predict a Customer":
    st.title("Predict Customer Churn")
    st.caption("Enter customer attributes to estimate the model's churn score for the next 90 days.")

    if not model_ready:
        st.warning("Model artifacts are required. Run notebooks 04, 05 and 06 first.")
    else:
        with st.form("individual_prediction_form"):
            st.subheader("Customer information")
            a, b, c = st.columns(3)
            with a:
                age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
                region = st.selectbox("Region", ["Metro", "Tier 1", "Tier 2", "Rural"])
                employment_type = st.selectbox("Employment type", ["Salaried", "Self-employed", "Unemployed", "Gig/Contract"])
                annual_income_inr = st.number_input("Annual income (INR)", min_value=0.0, value=500000.0, step=10000.0)
                account_tenure_months = st.number_input("Account tenure (months)", min_value=0, value=24, step=1)
            with b:
                app_plan = st.selectbox("App plan", ["Basic", "Plus", "Premium"])
                monthly_transactions = st.number_input("Monthly transactions", min_value=0, value=8, step=1)
                monthly_spend_inr = st.number_input("Monthly spend (INR)", min_value=0.0, value=800.0, step=50.0)
                average_balance_inr = st.number_input("Average balance (INR)", min_value=0.0, value=9000.0, step=500.0)
                failed_payments_6m = st.number_input("Failed payments in last 6 months", min_value=0, value=0, step=1)
            with c:
                support_tickets_6m = st.number_input("Support tickets in last 6 months", min_value=0, value=0, step=1)
                login_days_unknown = st.checkbox("Days since last login is unknown / special marker")
                days_since_last_login = st.number_input(
                    "Days since last login", min_value=0, max_value=365,
                    value=7, step=1, disabled=login_days_unknown,
                )
                has_savings_goal = st.selectbox("Has savings goal", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
                auto_save_enabled = st.selectbox("Auto-save enabled", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")

            predict_clicked = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

        if predict_clicked:
            input_row = {
                "age": age,
                "region": region,
                "employment_type": employment_type,
                "annual_income_inr": annual_income_inr,
                "account_tenure_months": account_tenure_months,
                "app_plan": app_plan,
                "monthly_transactions": monthly_transactions,
                "monthly_spend_inr": monthly_spend_inr,
                "average_balance_inr": average_balance_inr,
                "failed_payments_6m": failed_payments_6m,
                "support_tickets_6m": support_tickets_6m,
                "days_since_last_login": SPECIAL_LOGIN_MARKER if login_days_unknown else days_since_last_login,
                "has_savings_goal": has_savings_goal,
                "auto_save_enabled": auto_save_enabled,
            }
            try:
                input_df = pd.DataFrame([input_row])
                features = model_input_frame(input_df, bundle["feature_columns"])
                transformed = bundle["preprocessor"].transform(features)
                score = float(bundle["model"].predict_proba(transformed)[0, 1])
                category = str(assign_risk_category([score], bundle["threshold"])[0])
                prediction = int(score >= bundle["threshold"])

                st.divider()
                st.subheader("Prediction result")
                x1, x2, x3 = st.columns(3)
                x1.metric("Model churn score", f"{score * 100:.2f}%")
                x2.metric("Risk category", category)
                x3.metric("Predicted churn label", "Churn" if prediction else "No churn")
                st.progress(min(max(score, 0.0), 1.0), text="Model-estimated churn score")
                if category == "High":
                    st.error("High risk: consider prioritizing a retention review and personalized outreach.")
                elif category == "Medium":
                    st.warning("Medium risk: consider monitoring engagement and reviewing recent service issues.")
                else:
                    st.success("Low risk: continue normal customer engagement and monitoring.")
                st.caption(
                    f"Risk bands: Low < {LOW_MEDIUM_BOUNDARY:.2f}; Medium from {LOW_MEDIUM_BOUNDARY:.2f} "
                    f"to below {bundle['threshold']:.4f}; High ≥ {bundle['threshold']:.4f}. "
                    "The model score is not a guarantee of churn or a calibrated financial probability."
                )
            except Exception as exc:
                st.error("Prediction could not be completed. Check the input fields and model artifacts.")
                st.exception(exc)


# -----------------------------------------------------------------------------
# Page: Batch risk scoring for every database customer
# -----------------------------------------------------------------------------
elif page == "Customer Risk Scoring":
    st.title("Customer Risk Scoring")
    st.caption("Apply the selected trained model to all customers stored in MySQL.")

    if customer_df is None:
        st.info("Connect to MySQL to score the customer records.")
    elif not model_ready:
        st.warning("Model artifacts are required. Run notebooks 04, 05 and 06 first.")
    else:
        st.write(
            f"The database currently contains **{len(customer_df):,}** customer records. "
            "The scoring process uses the saved preprocessor and selected model. "
            "The historical `churn_90d` label and `risk_segment` are not used as model inputs."
        )
        if st.button("Generate / refresh risk report for all customers", type="primary"):
            try:
                with st.spinner("Scoring customer records..."):
                    scored = score_customer_frame(customer_df, bundle)
                    RISK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    report_path = RISK_OUTPUT_DIR / "full_customer_churn_risk_report.csv"
                    export_columns = [
                        "customer_id", "predicted_churn_score", "predicted_churn_90d", "risk_category",
                        "age", "region", "employment_type", "app_plan", "account_tenure_months",
                        "monthly_transactions", "failed_payments_6m", "support_tickets_6m",
                        "days_since_last_login", "has_savings_goal", "auto_save_enabled",
                    ]
                    export_columns = [column for column in export_columns if column in scored.columns]
                    export_df = scored[export_columns].copy()
                    export_df.to_csv(report_path, index=False)
                    st.session_state["scored_customers"] = scored
                    st.session_state["scored_report_path"] = str(report_path)
                st.success(f"Scored {len(scored):,} customers. Report saved to {report_path.relative_to(PROJECT_ROOT)}.")
            except Exception as exc:
                st.error("Customer scoring failed.")
                st.exception(exc)

        scored = st.session_state.get("scored_customers")
        if scored is not None:
            summary = risk_summary(scored)
            st.subheader("Predicted risk distribution")
            m1, m2, m3 = st.columns(3)
            for col, category in zip([m1, m2, m3], ["High", "Medium", "Low"]):
                count = int(summary.loc[summary["risk_category"] == category, "customer_count"].iloc[0])
                col.metric(f"{category} risk customers", f"{count:,}")
            left, right = st.columns(2)
            with left:
                st.bar_chart(summary.set_index("risk_category")[["customer_count"]])
            with right:
                st.bar_chart(summary.set_index("risk_category")[["average_model_score_percentage"]])
            st.dataframe(summary, hide_index=True, use_container_width=True)

            st.subheader("Highest model scores")
            highest = scored.sort_values("predicted_churn_score", ascending=False).head(25)
            visible_cols = [
                col for col in ["customer_id", "predicted_churn_score", "risk_category", "region", "app_plan", "account_tenure_months"]
                if col in highest.columns
            ]
            st.dataframe(highest[visible_cols], hide_index=True, use_container_width=True)

            report_path = Path(st.session_state["scored_report_path"])
            export_df = pd.read_csv(report_path, dtype={"customer_id": str})
            st.download_button(
                "Download full customer risk report (CSV)",
                data=csv_bytes(export_df),
                file_name="full_customer_churn_risk_report.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption(
                f"Model: {bundle['model_name']} · High-risk threshold: {bundle['threshold']:.6f}. "
                "Risk categories are operational bands based on model scores."
            )
        else:
            st.info("Click the button above to generate predictions and risk categories for all database customers.")


# -----------------------------------------------------------------------------
# Page: Customer Explorer
# -----------------------------------------------------------------------------
elif page == "Customer Explorer":
    st.title("Customer Explorer")
    st.caption("Search and review customer records stored in the MySQL database.")

    if customer_df is None:
        st.info("Connect to MySQL to explore customer records.")
    else:
        customer_ids = customer_df["customer_id"].astype(str).tolist()
        search_id = st.text_input("Search by customer ID", placeholder="Example: FS100000")
        if search_id.strip():
            selected = customer_df.loc[
                customer_df["customer_id"].astype(str).str.contains(re.escape(search_id.strip()), case=False, na=False)
            ].head(100)
        else:
            selected = customer_df.head(100)

        st.dataframe(selected, hide_index=True, use_container_width=True)
        st.caption(f"Showing {len(selected):,} matching rows (maximum 100).")

        if len(selected):
            chosen_id = st.selectbox("View one customer", selected["customer_id"].astype(str).tolist())
            record = customer_df.loc[customer_df["customer_id"].astype(str) == chosen_id].iloc[0]
            st.subheader(f"Customer {chosen_id}")
            st.json({key: (None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value)
                     for key, value in record.to_dict().items()})


# -----------------------------------------------------------------------------
# Page: Model information
# -----------------------------------------------------------------------------
elif page == "Model Information":
    st.title("Model Information & Evaluation")
    if not model_ready:
        st.warning("Model artifacts have not been loaded.")
    else:
        config = bundle["selected_config"]
        st.write(f"**Selected model:** {bundle['model_name']}")
        st.write(f"**Model selection metric:** {config.get('selection_metric', 'Validation PR-AUC')}")
        st.write(f"**Selected classification threshold:** {bundle['threshold']:.6f}")
        st.write(f"**Threshold selection:** {config.get('threshold_selection_method', 'Configured in final evaluation')}")

        metrics = config.get("test_metrics", {})
        if metrics:
            st.subheader("Final test-set metrics")
            metric_labels = [
                ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                ("F1-score", "f1_score"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"),
            ]
            cols = st.columns(3)
            for index, (label, key) in enumerate(metric_labels):
                if key in metrics:
                    cols[index % 3].metric(label, f"{float(metrics[key]):.4f}")
        st.subheader("Model input features")
        st.write(bundle["feature_columns"])
        st.caption(
            "customer_id, risk_segment and the historical churn target are excluded from model inputs. "
            "The model was trained on the GUVI dataset; live predictions should be treated as decision support, not certainty."
        )


st.sidebar.divider()
st.sidebar.caption("GUVI AIML Mini Project · FinTech Customer Churn Prediction")
