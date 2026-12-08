import os
import smtplib
from pathlib import Path
from email.message import EmailMessage

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

load_dotenv(PROJECT_DIR / ".env")


# ============================================================
# DATA PATHS
# ============================================================

ENSEMBLE_PATH = DATA_DIR / "personalized_ensemble_results.csv"
EXPLANATION_PATH = DATA_DIR / "alert_explanations.csv"
SCENARIO_PATH = DATA_DIR / "alert_scenario_mapping.csv"
SHAP_PATH = DATA_DIR / "shap_daily_feature_importance.csv"
BEHAVIOR_PATH = DATA_DIR / "user_behavior_features.csv"
DAILY_FEATURES_PATH = DATA_DIR / "daily_features.csv"
PSYCHOMETRIC_PATH = Path(r"D:\CERT_Dataset\r4.2\r4.2\psychometric.csv")

EMAIL_LOG_PATH = DATA_DIR / "email_alert_log.csv"


# ============================================================
# EMAIL CONFIGURATION
# ============================================================

EMAIL_SENDER = os.getenv("EMAIL_SENDER")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
ALERT_RECIPIENT = os.getenv("ALERT_RECIPIENT")


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Insider Threat Detection SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #f7f8fa;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 1.2rem;
        margin-bottom: 0.7rem;
    }

    .risk-high {
        background-color: #fee2e2;
        padding: 12px;
        border-radius: 8px;
        border-left: 5px solid #dc2626;
    }

    .risk-medium {
        background-color: #fef3c7;
        padding: 12px;
        border-radius: 8px;
        border-left: 5px solid #d97706;
    }

    .risk-low {
        background-color: #dcfce7;
        padding: 12px;
        border-radius: 8px;
        border-left: 5px solid #16a34a;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ Insider Threat Detection SOC</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "User Behaviour Analysis • Isolation Forest • LSTM Autoencoder • "
    "SHAP • Explainable Alerts"
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    ensemble = pd.read_csv(ENSEMBLE_PATH)

    explanations = pd.read_csv(EXPLANATION_PATH)

    scenarios = pd.read_csv(SCENARIO_PATH)

    shap_importance = pd.read_csv(SHAP_PATH)

    behavior = pd.read_csv(BEHAVIOR_PATH)

    daily_features = pd.read_csv(DAILY_FEATURES_PATH)

    psychometric = pd.read_csv(PSYCHOMETRIC_PATH)

    return (
        ensemble,
        explanations,
        scenarios,
        shap_importance,
        behavior,
        daily_features,
        psychometric,
    )


try:

    (
        ensemble,
        explanations,
        scenarios,
        shap_importance,
        behavior,
        daily_features,
        psychometric,
    ) = load_data()

except Exception as e:

    st.error("Unable to load project data.")

    st.exception(e)

    st.stop()


# ============================================================
# DATA CLEANING
# ============================================================

ensemble["day"] = pd.to_datetime(
    ensemble["day"],
    errors="coerce",
)

daily_features["day"] = pd.to_datetime(
    daily_features["day"],
    errors="coerce",
)

explanations["day"] = pd.to_datetime(
    explanations["day"],
    errors="coerce",
)

scenarios["day"] = pd.to_datetime(
    scenarios["day"],
    errors="coerce",
)

# ============================================================
# EMPLOYEE NAME MAPPING FROM LDAP
# ============================================================

LDAP_DIR = Path(r"D:\CERT_Dataset\r4.2\r4.2\LDAP")


@st.cache_data
def load_employee_names():

    ldap_files = sorted(
        LDAP_DIR.glob("*.csv")
    )

    ldap_data = []

    for file in ldap_files:

        try:

            df = pd.read_csv(file)

            required_columns = [
                "employee_name",
                "user_id",
            ]

            if all(
                col in df.columns
                for col in required_columns
            ):

                ldap_data.append(
                    df[
                        [
                            "employee_name",
                            "user_id",
                        ]
                    ].copy()
                )

        except Exception:
            continue

    if not ldap_data:

        return pd.DataFrame(
            columns=[
                "user",
                "employee_name",
            ]
        )

    employee_names = pd.concat(
        ldap_data,
        ignore_index=True,
    )

    employee_names = employee_names.rename(
        columns={
            "user_id": "user",
        }
    )

    employee_names = employee_names.dropna(
        subset=[
            "user",
            "employee_name",
        ]
    )

    # Remove duplicate monthly records
    # while keeping the first known mapping.
    employee_names = employee_names.drop_duplicates(
        subset=["user"],
        keep="first",
    )

    return employee_names


employee_names = load_employee_names()


# ------------------------------------------------------------
# MERGE EMPLOYEE NAMES WITH MODEL RESULTS
# ------------------------------------------------------------

ensemble = ensemble.merge(
    employee_names,
    on="user",
    how="left",
)


# ------------------------------------------------------------
# FALLBACK TO USER ID IF NAME IS NOT FOUND
# ------------------------------------------------------------

ensemble["employee_name"] = (
    ensemble["employee_name"]
    .fillna(ensemble["user"])
)

       
       
   


# ============================================================
# EMAIL FUNCTIONS
# ============================================================

def load_email_log():

    if EMAIL_LOG_PATH.exists():

        try:

            log = pd.read_csv(EMAIL_LOG_PATH)

            if not log.empty:

                log["day"] = pd.to_datetime(
                    log["day"],
                    errors="coerce",
                )

            return log

        except Exception:

            return pd.DataFrame(
                columns=[
                    "user",
                    "day",
                    "ensemble_score",
                    "recipient",
                    "sent_at",
                ]
            )

    return pd.DataFrame(
        columns=[
            "user",
            "day",
            "ensemble_score",
            "recipient",
            "sent_at",
        ]
    )


def email_already_sent(user, day):

    log = load_email_log()

    if log.empty:
        return False

    target_day = pd.to_datetime(day)

    matches = log[
        (log["user"].astype(str) == str(user))
        & (
            log["day"].dt.strftime("%Y-%m-%d")
            == target_day.strftime("%Y-%m-%d")
        )
    ]

    return not matches.empty


def save_email_log(
    user,
    day,
    ensemble_score,
    recipient,
):

    log = load_email_log()

    new_record = pd.DataFrame(
        [
            {
                "user": user,
                "day": pd.to_datetime(day).strftime("%Y-%m-%d"),
                "ensemble_score": ensemble_score,
                "recipient": recipient,
                "sent_at": pd.Timestamp.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        ]
    )

    log = pd.concat(
        [log, new_record],
        ignore_index=True,
    )

    log.to_csv(
        EMAIL_LOG_PATH,
        index=False,
    )


def send_dashboard_alert_email(
    user,
    day,
    ensemble_score,
    explanation,
    scenarios_text,
    investigation_priority,
):

    if not EMAIL_SENDER:

        raise ValueError(
            "EMAIL_SENDER is missing in .env"
        )

    if not EMAIL_PASSWORD:

        raise ValueError(
            "EMAIL_PASSWORD is missing in .env"
        )

    if not ALERT_RECIPIENT:

        raise ValueError(
            "ALERT_RECIPIENT is missing in .env"
        )

    message = EmailMessage()

    message["Subject"] = (
        f"Insider Threat Alert - {user}"
    )

    message["From"] = EMAIL_SENDER

    message["To"] = ALERT_RECIPIENT

    message.set_content(
        f"""
INSIDER THREAT ALERT
====================

User: {user}

Date: {pd.to_datetime(day).strftime("%Y-%m-%d")}

Ensemble Anomaly Score:
{ensemble_score:.4f}

Investigation Priority:
{investigation_priority}

Potential Scenarios:
{scenarios_text}

Explanation:
{explanation}

This alert was generated by the
Insider Threat Detection System.

Please investigate the user's activity
through the SOC dashboard.
"""
    )

    with smtplib.SMTP(
        "smtp.gmail.com",
        587,
    ) as server:

        server.starttls()

        server.login(
            EMAIL_SENDER,
            EMAIL_PASSWORD,
        )

        server.send_message(message)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard",
        "Alert Investigation",
        "Model Information",
    ],
)


# ============================================================
# COMMON STATISTICS
# ============================================================

users_monitored = ensemble["user"].nunique()

user_days = len(ensemble)

ml_alerts = int(
    ensemble["ensemble_alert"].sum()
    if "ensemble_alert" in ensemble.columns
    else 0
)


# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.header("📊 Security Operations Dashboard")

    st.write(
        "Overview of anomalous employee behaviour "
        "identified by the insider-threat detection pipeline."
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "👥 Users Monitored",
            f"{users_monitored:,}",
        )

    with col2:

        st.metric(
            "📅 User-Days",
            f"{user_days:,}",
        )

    with col3:

        st.metric(
            "🚨 ML Alerts",
            f"{ml_alerts:,}",
        )

    with col4:

        if "investigation_priority" in scenarios.columns:

            high_priority = int(
                (
                    scenarios[
                        "investigation_priority"
                    ] == 3
                ).sum()
            )

        else:

            high_priority = 0

        st.metric(
            "🔴 High Priority",
            f"{high_priority:,}",
        )

    st.divider()

    # --------------------------------------------------------
    # HIGH RISK ALERTS
    # --------------------------------------------------------

    st.subheader(
        "🚨 Highest-Risk Anomalous Days"
    )

    display_columns = [
        "employee_name",
        "user",
        "day",
        "ensemble_score",
        "investigation_priority",
        "potential_scenarios",
    ]

    available_columns = [
        col
        for col in display_columns
        if col in ensemble.columns
        or col in scenarios.columns
    ]

    dashboard_table = ensemble[
        ensemble["ensemble_alert"] == 1
    ].copy()

    if not dashboard_table.empty:

        dashboard_table = dashboard_table.sort_values(
            "ensemble_score",
            ascending=False,
        )

        scenario_columns = [
            "user",
            "day",
            "potential_scenarios",
            "investigation_priority",
        ]

        existing_scenario_columns = [
            c
            for c in scenario_columns
            if c in scenarios.columns
        ]

        if existing_scenario_columns:

            dashboard_table = dashboard_table.merge(
                scenarios[
                    existing_scenario_columns
                ],
                on=["user", "day"],
                how="left",
            )

        dashboard_table = dashboard_table[
            [
                col
                for col in [
                    "employee_name",
                    "user",
                    "day",
                    "ensemble_score",
                    "potential_scenarios",
                    "investigation_priority",
                ]
                if col in dashboard_table.columns
            ]
        ].head(15)

        st.dataframe(
            dashboard_table,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No ML alerts are currently available."
        )


# ============================================================
# ALERT INVESTIGATION PAGE
# ============================================================

elif page == "Alert Investigation":

    st.header("🔎 Alert Investigation")

    st.write(
        "Investigate a specific employee and anomalous day "
        "using anomaly scores, behavioural explanations, "
        "scenario indicators, and detailed activity data."
    )

    # --------------------------------------------------------
    # EMPLOYEE SELECTION
    # --------------------------------------------------------

    users = sorted(
        ensemble["user"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_user = st.selectbox(
        "Select Employee",
        users,
    )

    user_records = ensemble[
        ensemble["user"] == selected_user
    ].copy()

    user_records = user_records.sort_values(
        "day",
        ascending=False,
    )

    if user_records.empty:

        st.warning(
            "No records found for this employee."
        )

        st.stop()

    # --------------------------------------------------------
    # DATE SELECTION
    # --------------------------------------------------------

    date_options = (
        user_records["day"]
        .dt.strftime("%Y-%m-%d")
        .dropna()
        .unique()
        .tolist()
    )

    selected_day = st.selectbox(
        "Select Date",
        date_options,
    )

    selected_record = user_records[
        user_records["day"]
        .dt.strftime("%Y-%m-%d")
        == selected_day
    ]

    if selected_record.empty:

        st.warning(
            "No record found for this employee/date."
        )

        st.stop()

    selected = selected_record.iloc[0]

    # --------------------------------------------------------
    # EMPLOYEE INFORMATION
    # --------------------------------------------------------

    st.subheader(
        "👤 Employee Information"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Employee",
            str(
                selected.get(
                    "employee_name",
                    selected_user,
                )
            ),
        )

    with col2:

        st.metric(
            "User ID",
            selected_user,
        )

    with col3:

        st.metric(
            "Date",
            selected_day,
        )

    with col4:

        st.metric(
            "Ensemble Score",
            f"{selected['ensemble_score']:.4f}",
        )

    # --------------------------------------------------------
    # ALERT STATUS
    # --------------------------------------------------------

    st.subheader(
        "🚨 Alert Status"
    )

    alert_value = int(
        selected.get(
            "ensemble_alert",
            0,
        )
    )

    if alert_value == 1:

        st.error(
            "🚨 ML ALERT: Suspicious behavioural activity detected."
        )

    else:

        st.success(
            "✅ No ML alert for this user-day."
        )

    # --------------------------------------------------------
    # SCENARIO INFORMATION
    # --------------------------------------------------------

    scenario_match = scenarios[
        (scenarios["user"] == selected_user)
        & (
            scenarios["day"].dt.strftime("%Y-%m-%d")
            == selected_day
        )
    ]

    if not scenario_match.empty:

        scenario_record = scenario_match.iloc[0]

        potential_scenarios = scenario_record.get(
            "potential_scenarios",
            "None identified",
        )

        scenario_count = scenario_record.get(
            "scenario_indicator_count",
            0,
        )

        investigation_priority = scenario_record.get(
            "investigation_priority",
            0,
        )

        investigation_label = scenario_record.get(
            "investigation_label",
            "No investigation priority assigned",
        )

    else:

        potential_scenarios = (
            "None identified"
        )

        scenario_count = 0

        investigation_priority = 0

        investigation_label = (
            "No investigation priority assigned"
        )

    st.subheader(
        "🧩 Threat Scenario Indicators"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Scenario Indicators",
            int(scenario_count),
        )

    with col2:

        st.metric(
            "Investigation Priority",
            int(investigation_priority),
        )

    with col3:

        st.write("**Potential Scenarios**")

        st.write(
            potential_scenarios
        )

    # --------------------------------------------------------
    # PLAIN ENGLISH EXPLANATION
    # --------------------------------------------------------

    st.subheader(
        "🧠 Plain-English Alert Explanation"
    )

    explanation_match = explanations[
        (explanations["user"] == selected_user)
        & (
            explanations["day"].dt.strftime("%Y-%m-%d")
            == selected_day
        )
    ]

    if not explanation_match.empty:

        explanation_record = (
            explanation_match.iloc[0]
        )

        if (
            "plain_english_explanation"
            in explanation_record.index
        ):

            explanation = explanation_record[
                "plain_english_explanation"
            ]

        else:

            explanation = (
                "Behavioural deviations were detected "
                "for this employee."
            )

    else:

        explanation = (
            "No detailed explanation is available "
            "for this user-day."
        )

    st.info(
        explanation
    )

    # ========================================================
    # EMPLOYEE ACTIVITY DRILL-DOWN
    # ========================================================

    st.divider()

    st.header(
        "📈 Employee Activity Drill-down"
    )

    st.write(
        "Detailed activity recorded for the selected "
        "employee on the selected day."
    )

    # --------------------------------------------------------
    # GET SELECTED USER'S DAILY ACTIVITY
    # --------------------------------------------------------

    activity_user = daily_features[
        daily_features["user"] == selected_user
    ].copy()

    activity_user["day"] = pd.to_datetime(
        activity_user["day"],
        errors="coerce",
    )

    selected_activity = activity_user[
        activity_user["day"].dt.strftime(
            "%Y-%m-%d"
        )
        == selected_day
    ]

    if selected_activity.empty:

        st.warning(
            "No detailed daily activity record "
            "was found for this employee/date."
        )

    else:

        activity = selected_activity.iloc[0]

        # ----------------------------------------------------
        # LOGIN ACTIVITY
        # ----------------------------------------------------

        st.subheader(
            "🔐 Login Activity"
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric(
                "Total Logons",
                int(
                    activity["total_logons"]
                ),
            )

        with c2:

            st.metric(
                "Unique PCs",
                int(
                    activity["unique_pcs"]
                ),
            )

        with c3:

            st.metric(
                "After-Hours Logons",
                int(
                    activity[
                        "after_hours_logons"
                    ]
                ),
            )

        with c4:

            st.metric(
                "Weekend Logons",
                int(
                    activity[
                        "weekend_logons"
                    ]
                ),
            )

        # ----------------------------------------------------
        # FILE ACTIVITY
        # ----------------------------------------------------

        st.subheader(
            "📁 File Activity"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "File Events",
                int(
                    activity["file_events"]
                ),
            )

        with c2:

            st.metric(
                "Unique Files",
                int(
                    activity["unique_files"]
                ),
            )

        # ----------------------------------------------------
        # EMAIL ACTIVITY
        # ----------------------------------------------------

        st.subheader(
            "📧 Email Activity"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Email Events",
                int(
                    activity["email_events"]
                ),
            )

        with c2:

            st.metric(
                "Unique Recipients",
                int(
                    activity[
                        "unique_email_recipients"
                    ]
                ),
            )

        # ----------------------------------------------------
        # WEB ACTIVITY
        # ----------------------------------------------------

        st.subheader(
            "🌐 Web Activity"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "HTTP Events",
                int(
                    activity["http_events"]
                ),
            )

        with c2:

            st.metric(
                "Unique Websites",
                int(
                    activity[
                        "unique_websites"
                    ]
                ),
            )

        # ----------------------------------------------------
        # USB / DEVICE ACTIVITY
        # ----------------------------------------------------

        st.subheader(
            "💾 Device / USB Activity"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Device Events",
                int(
                    activity["device_events"]
                ),
            )

        with c2:

            st.metric(
                "Unique Device PCs",
                int(
                    activity[
                        "unique_device_pcs"
                    ]
                ),
            )

        # ----------------------------------------------------
        # ACTIVITY SUMMARY TABLE
        # ----------------------------------------------------

        st.subheader(
            "📋 Daily Activity Summary"
        )

        activity_summary = pd.DataFrame(
            {
                "Activity Category": [
                    "Login",
                    "Login",
                    "Login",
                    "Login",
                    "File",
                    "File",
                    "Email",
                    "Email",
                    "Web",
                    "Web",
                    "Device",
                    "Device",
                ],
                "Metric": [
                    "Total Logons",
                    "Unique PCs",
                    "After-Hours Logons",
                    "Weekend Logons",
                    "File Events",
                    "Unique Files",
                    "Email Events",
                    "Unique Recipients",
                    "HTTP Events",
                    "Unique Websites",
                    "Device Events",
                    "Unique Device PCs",
                ],
                "Value": [
                    int(
                        activity["total_logons"]
                    ),
                    int(
                        activity["unique_pcs"]
                    ),
                    int(
                        activity[
                            "after_hours_logons"
                        ]
                    ),
                    int(
                        activity[
                            "weekend_logons"
                        ]
                    ),
                    int(
                        activity["file_events"]
                    ),
                    int(
                        activity["unique_files"]
                    ),
                    int(
                        activity["email_events"]
                    ),
                    int(
                        activity[
                            "unique_email_recipients"
                        ]
                    ),
                    int(
                        activity["http_events"]
                    ),
                    int(
                        activity[
                            "unique_websites"
                        ]
                    ),
                    int(
                        activity["device_events"]
                    ),
                    int(
                        activity[
                            "unique_device_pcs"
                        ]
                    ),
                ],
            }
        )

        st.dataframe(
            activity_summary,
            use_container_width=True,
            hide_index=True,
        )

    # ========================================================
    # USER BEHAVIOURAL PROFILE
    # ========================================================

    st.divider()

    st.subheader(
        "👤 User Behavioural Profile"
    )

    behavior_match = behavior[
        behavior["user"] == selected_user
    ]

    if not behavior_match.empty:

        behavior_record = behavior_match.iloc[0]

        profile_data = {}

        for column in behavior_record.index:

            if column == "user":
                continue

            value = behavior_record[column]

            if pd.notna(value):

                profile_data[column] = value

        if profile_data:

            profile_df = pd.DataFrame(
                {
                    "Behavioural Feature":
                        list(profile_data.keys()),
                    "Value":
                        list(profile_data.values()),
                }
            )

            st.dataframe(
                profile_df,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No behavioural profile information available."
            )

    else:

        st.info(
            "No behavioural profile found for this employee."
        )

    # ========================================================
    # EMAIL ALERT
    # ========================================================

    st.divider()

    st.subheader(
        "📧 Email Alert"
    )

    if alert_value != 1:

        st.info(
            "Email alerts are available only for "
            "ML alerts."
        )

    else:

        already_sent = email_already_sent(
            selected_user,
            selected_day,
        )

        if already_sent:

            st.success(
                "✅ An email alert has already been "
                "sent for this employee/date."
            )

        else:

            if investigation_priority == 3:

                st.warning(
                    "⚠️ High-priority investigation: "
                    "this alert has multiple scenario indicators."
                )

            st.write(
                f"Alert recipient: "
                f"**{ALERT_RECIPIENT or 'Not configured'}**"
            )

            send_button = st.button(
                "📧 Send Email Alert",
                type="primary",
            )

            if send_button:

                try:

                    send_dashboard_alert_email(
                        user=selected_user,
                        day=selected_day,
                        ensemble_score=float(
                            selected[
                                "ensemble_score"
                            ]
                        ),
                        explanation=explanation,
                        scenarios_text=str(
                            potential_scenarios
                        ),
                        investigation_priority=int(
                            investigation_priority
                        ),
                    )

                    save_email_log(
                        user=selected_user,
                        day=selected_day,
                        ensemble_score=float(
                            selected[
                                "ensemble_score"
                            ]
                        ),
                        recipient=ALERT_RECIPIENT,
                    )

                    st.success(
                        "✅ Email alert sent successfully."
                    )

                except Exception as e:

                    st.error(
                        "❌ Failed to send email alert."
                    )

                    st.exception(e)

    # ========================================================
    # INVESTIGATION NOTE
    # ========================================================

    st.divider()

    st.subheader(
        "📝 Investigation Note"
    )

    st.write(
        "The detected anomaly should be treated as an "
        "investigation signal rather than proof of malicious "
        "activity. Analysts should review the employee's "
        "activity and organizational context before taking action."
    )


# ============================================================
# MODEL INFORMATION PAGE
# ============================================================

elif page == "Model Information":

    st.header(
        "🧠 Model & System Information"
    )

    st.write(
        "Technical overview of the insider-threat "
        "detection architecture."
    )

    # --------------------------------------------------------
    # ARCHITECTURE
    # --------------------------------------------------------

    st.subheader(
        "🏗️ System Architecture"
    )

    st.markdown(
        """
        **1. Data Collection**

        Five major employee activity sources are processed:

        - Login / logout activity
        - File activity
        - Email activity
        - Web browsing activity
        - Device / USB activity

        **2. Daily Feature Engineering**

        Activity is aggregated into a per-user daily
        behavioural feature matrix containing 12 activity
        features.

        **3. Peer-Group Normalisation**

        Daily behaviour is compared with other employees
        on the same day using peer-group z-scores.

        **4. Personalised Baseline**

        Each employee is compared against their own
        historical behaviour using rolling personal
        baselines.

        **5. Isolation Forest**

        Detects unusual behavioural patterns at the
        individual user-day level.

        **6. LSTM Autoencoder**

        Learns temporal behavioural patterns and identifies
        unusual sequences through reconstruction error.

        **7. Weighted Ensemble**

        Combines Isolation Forest and LSTM anomaly scores.

        **8. SHAP**

        Provides global feature-importance information
        for model interpretation.

        **9. Scenario Indicators**

        Transparent behavioural rules provide potential
        indicators for data theft, IP theft, sabotage,
        fraud, accidental leakage, and espionage.

        **10. SOC Dashboard**

        Streamlit provides analyst-facing investigation,
        activity drill-down, explanations and email alerts.
        """
    )

    # --------------------------------------------------------
    # MODEL CONFIGURATION
    # --------------------------------------------------------

    st.subheader(
        "⚙️ Model Configuration"
    )

    config_df = pd.DataFrame(
        {
            "Component": [
                "Isolation Forest",
                "Isolation Forest Trees",
                "Isolation Forest Contamination",
                "LSTM Autoencoder",
                "LSTM Hidden Size",
                "LSTM Latent Size",
                "LSTM Training Epochs",
                "Ensemble Weight - IF",
                "Ensemble Weight - LSTM",
                "Daily Features",
                "Personal Baseline Window",
            ],
            "Configuration": [
                "IsolationForest",
                "300",
                "5%",
                "LSTM Autoencoder",
                "64",
                "32",
                "10",
                "50%",
                "50%",
                "12",
                "30 days",
            ],
        }
    )

    st.dataframe(
        config_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # ABLATION STUDY
    # --------------------------------------------------------

    st.subheader(
        "📊 Model Comparison"
    )

    ablation_path = (
        DATA_DIR / "ablation_common_results.csv"
    )

    if ablation_path.exists():

        ablation = pd.read_csv(
            ablation_path
        )

        st.dataframe(
            ablation,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Evaluation uses user-level insider labels as "
            "a proxy for positive user-days. These labels "
            "do not confirm that every flagged day was malicious."
        )

    else:

        st.info(
            "Ablation results file not found."
        )

    # --------------------------------------------------------
    # SHAP FEATURE IMPORTANCE
    # --------------------------------------------------------

    st.subheader(
        "🔍 SHAP Feature Importance"
    )

    if not shap_importance.empty:

        st.dataframe(
            shap_importance.head(15),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "SHAP importance shows which features contribute "
            "most strongly to model output across the analysed "
            "sample. It should not be interpreted as causal evidence."
        )

    # --------------------------------------------------------
    # EMAIL ALERT SYSTEM
    # --------------------------------------------------------

    st.subheader(
        "📧 Email Alert System"
    )

    email_status = pd.DataFrame(
        {
            "Configuration": [
                "Sender configured",
                "Recipient configured",
                "SMTP server",
                "SMTP port",
                "Alert log",
            ],
            "Status": [
                "Yes"
                if EMAIL_SENDER
                else "No",

                "Yes"
                if ALERT_RECIPIENT
                else "No",

                "smtp.gmail.com",

                "587",

                str(EMAIL_LOG_PATH),
            ],
        }
    )

    st.dataframe(
        email_status,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # EMAIL LOG
    # --------------------------------------------------------

    email_log = load_email_log()

    if not email_log.empty:

        st.write(
            "**Previously Sent Alerts**"
        )

        st.dataframe(
            email_log.sort_values(
                "sent_at",
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )

   

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    st.subheader(
        "🗂️ Dataset"
    )

    st.write(
        "**Dataset:** CMU CERT Insider Threat Test Dataset r4.2"
    )

    st.write(
        "**Users monitored:** "
        f"{users_monitored:,}"
    )

    st.write(
        "**User-days in ensemble population:** "
        f"{len(ensemble):,}"
    )

    st.write(
        "**Daily feature records:** "
        f"{len(daily_features):,}"
    )

    st.write(
        "**Daily activity features:** 12"
    )

    st.write(
        "**ML models:** Isolation Forest + LSTM Autoencoder"
    )