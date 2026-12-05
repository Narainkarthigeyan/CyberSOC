import os
import html
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import requests
import re
from datetime import datetime
import plotly.graph_objects as go

st.set_page_config(page_title="CyberSOC | Threat Intelligence", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

# Configurable for Kubernetes. Default uses the private Ollama EC2 IP.
OLLAMA_GENERATE_URL = os.getenv("OLLAMA_GENERATE_URL", "http://172.31.29.1:11434/api/generate")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"], [data-testid="stApp"] {font-family:Inter,sans-serif;}
.stApp {background: radial-gradient(circle at 80% 0%, #102b42 0%, #080f1d 40%, #080f1d 100%); color:#e5edf7;}
[data-testid="stSidebar"] {background:#0b1525; border-right:1px solid #20334a;}
[data-testid="stSidebar"] * {color:#d6e6f3;}
h1,h2,h3 {color:#eef8ff !important;letter-spacing:-.035em;}
.block-container {padding-top:2rem;max-width:1450px;}
.hero {background:linear-gradient(110deg,#102a43,#0c1b2d);border:1px solid #23465c;border-radius:20px;padding:30px 34px;margin-bottom:24px;}
.eyebrow {color:#4ee6ce;font-weight:700;font-size:12px;letter-spacing:2px;}
.hero-title {font-size:34px;font-weight:800;color:#f3f9ff;margin:10px 0;}
.hero-sub {color:#a7c1d3;font-size:15px;}
.metric-card {background:#101e30;border:1px solid #20364c;border-radius:16px;padding:22px 22px 18px;min-height:132px;}
.metric-label {color:#8fa9c0;font-size:13px;font-weight:600;}
.metric-value {color:#f2f8ff;font-size:30px;font-weight:800;margin:10px 0 3px;}
.metric-foot {color:#47d9c2;font-size:12px;}
.section-label {color:#cfe3f3;font-size:19px;font-weight:700;margin:12px 0 16px;}
.pill {display:inline-block;border-radius:99px;padding:6px 12px;background:#103b36;color:#65e8c9;font-size:12px;font-weight:700;}
.note {background:#0e1e2d;border-left:3px solid #4ee6ce;padding:14px 17px;color:#a8c2d5;border-radius:8px;}
.stButton>button {background:#27cdb8;color:#06131b;border:0;border-radius:10px;font-weight:700;padding:10px 20px;}
.stButton>button:hover {background:#60ead6;color:#06131b;}
[data-testid="stChatMessage"] {background:#102033;border:1px solid #203b50;border-radius:15px;}

/* Subtle cybersecurity grid and radar glow */
.stApp::before {content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
background-image:linear-gradient(rgba(54,209,203,.025) 1px,transparent 1px),
linear-gradient(90deg,rgba(54,209,203,.025) 1px,transparent 1px);
background-size:42px 42px;mask-image:linear-gradient(to bottom,black,transparent 85%);}
.stApp::after {content:"";position:fixed;right:-190px;top:80px;width:650px;height:650px;
border:1px solid rgba(50,218,208,.10);border-radius:50%;pointer-events:none;
box-shadow:0 0 0 90px rgba(50,218,208,.018),0 0 0 180px rgba(50,218,208,.014);}
[data-testid="stMainBlockContainer"] {position:relative;z-index:1;}
[data-testid="stMetric"] {background:#101e30;border:1px solid #20364c;border-radius:14px;padding:15px 18px;}
[data-testid="stMetricLabel"] {color:#92b3c8;}
[data-testid="stMetricValue"] {color:#eef9ff;}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input {background:#0e1c2c;color:#eaf6ff;}
[data-testid="stFileUploader"] {border-radius:14px;}
[data-testid="stTabs"] button {color:#bcd2e2;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:8px 6px;border-radius:10px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#173047;}
a {color:#4ee6ce;}
footer {visibility:hidden;}
</style>""", unsafe_allow_html=True)

def page_header(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="hero-title">{html.escape(title)}</div>'
        f'<div class="hero-sub">{html.escape(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )

def metric_card(label, value, foot):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{html.escape(str(label))}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div>'
        f'<div class="metric-foot">{html.escape(str(foot))}</div></div>',
        unsafe_allow_html=True,
    )

def style_chart(fig, height=330):
    fig.update_layout(
        height=height, margin=dict(l=12,r=12,t=18,b=12),
        paper_bgcolor="#101e30", plot_bgcolor="#101e30",
        font=dict(color="#afc8d8"),
        xaxis=dict(gridcolor="#20384b", zerolinecolor="#20384b"),
        yaxis=dict(gridcolor="#20384b", zerolinecolor="#20384b"),
    )

@st.cache_resource
def load_models():
    return joblib.load("xgboost_model.pkl"), joblib.load("isolation_forest_model.pkl")

@st.cache_resource
def load_full_data():
    return pd.read_csv("final_dataset.csv")

xgb_model, iso_model = load_models()
full_df = load_full_data()
required_columns = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                    "Flow Bytes/s", "Label"]
df = full_df[required_columns]

with st.sidebar:
    st.markdown("### 🛡️ CYBERSOC")
    st.caption("Cloud-Native Cyber Threat Detection and Monitoring System")
    st.divider()
    navigation = {
        "Overview": "Home",
        "Threat Analysis": "Threat Analysis",
        "ML Prediction": "ML Threat Prediction",
        "Model Performance": "Model Performance",
        "Attack Analytics": "Attack Analytics",
        "AI Security Assistant": "AI Security Assistant",
        "System Architecture": "System Architecture",
    }
    selection = st.radio("WORKSPACE", list(navigation), label_visibility="collapsed")
    page = navigation[selection]
    st.divider()
    st.markdown('<span class="pill">MACHINE LEARNING + DEVOPS + CYBER SECURITY</span>', unsafe_allow_html=True)
    st.caption("XGBoost · Isolation Forest · Phi-3 Mini")
    st.caption("Data views reflect the loaded CICIDS2017 dataset, not a live packet feed.")

if page == "Home":
    page_header("SECURITY OPERATIONS / OVERVIEW", "Cyber Threat Command Center",
                "Unified machine-learning detection, anomaly intelligence, and AI-assisted incident analysis.")
    cards = [
        ("XGBOOST ACCURACY", "99.90%", "Reported evaluation metric"),
        ("ISOLATION FOREST", "83%", "Reported evaluation metric"),
        ("DATASET RECORDS", f"{len(full_df):,}", "Loaded CICIDS2017 records"),
        ("AI ANALYST", "Phi-3 Mini", "Ollama"),
    ]
    for col, card in zip(st.columns(4), cards):
        with col:
            metric_card(*card)
    st.write("")
    left, right = st.columns([1.65, 1], gap="large")
    # Charts are dataset summaries, not invented live traffic.
    with left:
        st.markdown('<div class="section-label">Network flow features · dataset sample</div>', unsafe_allow_html=True)
        sample = df.sample(min(1500, len(df)), random_state=42)
        plot_df = sample[["Flow Duration", "Total Fwd Packets", "Label"]].copy()
        plot_df["Flow Duration"] = pd.to_numeric(plot_df["Flow Duration"], errors="coerce")
        plot_df["Total Fwd Packets"] = pd.to_numeric(plot_df["Total Fwd Packets"], errors="coerce")
        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna()
        fig = go.Figure()
        for label, color in [(0, "#43d8c6"), (1, "#ff697f")]:
            subset = plot_df[plot_df["Label"] == label]
            fig.add_trace(go.Scattergl(
                x=subset["Flow Duration"], y=subset["Total Fwd Packets"],
                mode="markers", name="Benign" if label == 0 else "Attack",
                marker=dict(color=color, size=5, opacity=.55),
            ))
        style_chart(fig)
        fig.update_layout(xaxis_title="Flow duration", yaxis_title="Forward packets")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-label">DEVOPS - INT334 PROJECT 12302489</div>', unsafe_allow_html=True)
        counts = df["Label"].value_counts()
        labels = ["Benign" if str(v) == "0" else "Attack" if str(v) == "1" else str(v) for v in counts.index]
        fig = go.Figure(go.Pie(
            labels=labels, values=counts.values, hole=.68,
            marker=dict(colors=["#43d8c6" if name == "Benign" else "#ff697f" for name in labels]),
            textinfo="percent",
        ))
        style_chart(fig)
        fig.update_layout(legend=dict(orientation="h", y=-.1))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="section-label">Dataset overview</div>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Records", f"{len(full_df):,}")
    c2.metric("Features / columns", f"{full_df.shape[1]:,}")
    c3.metric("Attack-labeled records", f"{(df['Label'] == 1).sum():,}")
    with st.expander("Preview source dataset"):
        st.dataframe(full_df.head(10), use_container_width=True, hide_index=True)
    st.markdown('<div class="note">Dataset-derived charts are historical samples, not real-time Kubernetes or network telemetry. The reported model metrics are from your existing app.</div>', unsafe_allow_html=True)

elif page == "Threat Analysis":
    page_header('INCIDENT RESPONSE', 'Threat Analysis & Response', 'Analyze security logs, detect indicators of compromise, and generate AI-assisted recommendations.')
    input_method = st.radio("Choose Input Method",["Manual Log Input", "Upload Log File"])
    log_text = ""
    if input_method == "Manual Log Input":
        log_text = st.text_area("Enter Security Logs",height=250)
    else:
        uploaded_file = st.file_uploader("Upload Log File",type=["txt", "log"])
        if uploaded_file is not None:
            log_text = uploaded_file.read().decode("utf-8")
    st.markdown("---")
    if st.button("Analyze Threat"):
        with st.spinner("Performing Threat Analysis..."):
            #log preprocessing
            cleaned_log = log_text.lower()
            ip_pattern = r'(?:\d{1,3}\.){3}\d{1,3}'
            ip_addresses = re.findall(ip_pattern,cleaned_log)

            #log feature extraction
            failed_logins = cleaned_log.count("failed login")
            alerts = cleaned_log.count("alert")
            warnings = cleaned_log.count("warning")
            errors = cleaned_log.count("error")
            ip_count = len(ip_addresses)
            sample_input = np.array([[max(failed_logins, 1),max(alerts, 1),max(warnings, 1),max(ip_count, 1)]])

            #xgboost
            xgb_prediction = xgb_model.predict(sample_input)[0]
            xgb_probability = xgb_model.predict_proba(sample_input)[0][1]

            #isolation forest
            iso_prediction = iso_model.predict(sample_input)[0]

            #log analyzer
            cleaned_log = log_text.lower()
            ip_pattern = r'(?:\d{1,3}\.){3}\d{1,3}'
            ip_addresses = re.findall(ip_pattern,cleaned_log)
            attack_keywords = {
                "failed login": "Failed Login Attempts",
                "brute force": "Brute Force Attack",
                "sql injection": "SQL Injection",
                "xss": "Cross Site Scripting",
                "port scan": "Port Scanning",
                "ddos": "DDoS Attack",
                "phishing": "Phishing Attempt",
                "malware": "Malware Activity",
                "unauthorized access": "Unauthorized Access",
                "privilege escalation": "Privilege Escalation",
                "reverse shell": "Reverse Shell Activity",
                "command and control": "C2 Communication",
                "data exfiltration": "Data Exfiltration"}
            detected_attacks = []
            for keyword, attack_name in attack_keywords.items():
                if keyword in cleaned_log:
                    detected_attacks.append(attack_name)

            st.write("DETECTED ATTACKS")
            st.write(detected_attacks)
            # Threat Score Calculation
            threat_score = 0

            failed_logins = cleaned_log.count("failed login")

            if failed_logins > 0:
                threat_score += min(failed_logins * 5, 20)
            if "brute force" in cleaned_log:
                threat_score += 20
            if "malware" in cleaned_log:
                threat_score += 25
            if "sql injection" in cleaned_log:
                threat_score += 20
            if "xss" in cleaned_log:
                threat_score += 15
            if "port scan" in cleaned_log:
                threat_score += 10
            if "ddos" in cleaned_log:
                threat_score += 25
            if "unauthorized access" in cleaned_log:
                threat_score += 15
            if "privilege escalation" in cleaned_log:
                threat_score += 20
            if "reverse shell" in cleaned_log:
                threat_score += 30
            if "command and control" in cleaned_log:
                threat_score += 30
            if "data exfiltration" in cleaned_log:
                threat_score += 30
            threat_score = min(threat_score, 100)

            # Risk Level
            if threat_score >= 70:
                risk_level = "HIGH"
                threat_status = "CRITICAL"
            elif threat_score >= 40:
                risk_level = "MEDIUM"
                threat_status = "WARNING"
            else:
                risk_level = "LOW"
                threat_status = "NORMAL"
            
            recommended_actions = []
            if threat_score >= 70:
                recommended_actions.extend(["Block suspicious IPs","Investigate affected systems","Enable incident response procedures"])

            elif threat_score >= 40:
                recommended_actions.extend(["Monitor network activity","Review security logs"])

            else:
                recommended_actions.append("Continue Monitoring")

            prompt = f"""
            Threat Status: {threat_status}
            Risk Level: {risk_level}
            Threat Score: {threat_score}
            Detected Attacks:{', '.join(detected_attacks)}
            Explain the threat and give recommendations."""

            #summary
            st.markdown("---")
            st.header("Threat Summary")
            st.info(f"""
                Threat Status : {threat_status}
                Risk Level : {risk_level}
                Threat Score : {threat_score}/100
                Detected Attacks :{', '.join(detected_attacks) if detected_attacks else 'None'}
                Recommended Action :{recommended_actions[0] if recommended_actions else 'Continue Monitoring'}""")

            #severity banner
            if risk_level == "HIGH":
                st.error("HIGH RISK THREAT DETECTED")
            elif risk_level == "MEDIUM":
                st.warning("MEDIUM RISK THREAT DETECTED")
            else:
                st.success("LOW RISK THREAT")

            #metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Threat Status",threat_status)
            c2.metric("Risk Level",risk_level)
            c3.metric("Threat Score",f"{threat_score}/100")
            c4.metric("Heuristic Risk Index",f"{threat_score}/100")

            #risk guage
            st.subheader("Risk Level")
            st.progress(threat_score / 100)

            #tab
            tab1, tab2= st.tabs(
                ["Threat Details","Threat Report"])
            
            with tab1:
                st.subheader("Indicators of Compromise")
                ioc_data = pd.DataFrame({
                    "Indicator Type":["IP Address"] * len(ip_addresses) + ["Attack Type"] * len(detected_attacks), "Value": ip_addresses + detected_attacks})
                st.dataframe(ioc_data,use_container_width=True)
                st.subheader("Security Recommendations")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.warning("""
                    ### Immediate
                    - Block suspicious IPs
                    - Investigate anomalies""")
                with col2:
                    st.info("""
                    ### Short-Term
                    - Enable MFA
                    - Update firewall rules
                    - Restrict access""")
                with col3:
                    st.success("""
                    ### Long-Term

                    - Security audit
                    - Employee awareness training
                    - Continuous monitoring""")

            with tab2:
                report = f"""
                    AI THREAT INTELLIGENCE REPORT
                    Date:{datetime.now()}
                    Threat Status:{threat_status}
                    Risk Level:{risk_level}
                    Threat Score:{threat_score}/100
                    Detected Attacks:{detected_attacks}
                    Detected IP Addresses:{ip_addresses}
                    Recommendations:{recommended_actions}"""
                st.download_button(label="Download Threat Report",data=report,file_name="Threat_Report.txt",mime="text/plain")
                st.code(report)

#ml threat prediction
elif page == "ML Threat Prediction":
    page_header('MACHINE LEARNING', 'Network Threat Prediction', 'Inspect CICIDS2017 traffic records using XGBoost and Isolation Forest.')
    st.markdown("""
    Analyze real network traffic records from the CICIDS2017 dataset
    using XGBoost and Isolation Forest.""")
    selected_features = ["Flow Duration","Total Fwd Packets","Total Backward Packets","Flow Bytes/s"]
    if "selected_row" not in st.session_state:
        st.session_state.selected_row = 0

    col1, col2 = st.columns([4,1])
    with col1, col2:
        selected_row = st.slider(
            "Select Dataset Record",
            min_value=0,
            max_value=len(full_df)-1,
            value=st.session_state.selected_row
        )
    selected_data = full_df.iloc[selected_row]
    st.subheader("Selected Network Flow Record")
    st.dataframe(selected_data.to_frame().T,use_container_width=True)
    st.markdown("---")
    if st.button("Run Threat Prediction"):
        sample_input = np.array([selected_data[selected_features].values])
        prediction = xgb_model.predict(sample_input)[0]
        probability = xgb_model.predict_proba(sample_input)[0][1]
        anomaly = iso_model.predict(sample_input)[0]
        threat_score = int(probability * 100)
        if anomaly == -1:
            threat_score += 10
        threat_score = min(threat_score,100)

        st.subheader("Prediction Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction","Attack" if prediction == 1 else "Benign")
        c2.metric("Attack Probability",f"{probability*100:.2f}%")
        c3.metric("Anomaly Status","Anomaly" if anomaly == -1 else "Normal")
        c4.metric("Threat Score",f"{threat_score}/100")
        if threat_score > 80:
            st.error("HIGH RISK THREAT DETECTED")
        elif threat_score > 50:
            st.warning("MEDIUM RISK THREAT DETECTED")
        else:
            st.success("LOW RISK TRAFFIC")
        st.markdown("---")
        actual_label = selected_data["Label"]
        st.subheader("Truth Validation")
        st.metric("Actual Dataset Label",actual_label)

        if prediction == actual_label:
            st.success("Prediction matches dataset label")
        else:
            st.error("Prediction mismatch")

        #guage 2

        st.markdown("---")
        st.subheader("Feature Importance")
        feature_importance = pd.DataFrame({"Feature": selected_features, "Importance": xgb_model.feature_importances_})
        feature_importance = feature_importance.sort_values(by="Importance",ascending=True)
        fig, ax = plt.subplots(figsize=(10,6))
        ax.barh(feature_importance["Feature"], feature_importance["Importance"])
        ax.set_title("XGBoost Feature Importance")
        st.pyplot(fig)

        st.markdown("---")
        st.subheader("Selected Record Feature Values")
        feature_df = pd.DataFrame({"Feature": selected_features, "Value": selected_data[selected_features].values})
        st.dataframe(feature_df,use_container_width=True)

#trained models performance metrics
elif page == "Model Performance":
    page_header('MODEL EVALUATION', 'Detection Model Performance', 'Explore the reported evaluation metrics and model feature signals.')
    model_option = st.selectbox("Select Model", ["XGBoost", "Isolation Forest"])
    if model_option == "XGBoost":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", "99.90%")
        c2.metric("Precision", "99.65%")
        c3.metric("Recall", "99.79%")
        c4.metric("F1-Score", "99.72%")

    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", "83%")
        c2.metric("Precision", "49%")
        c3.metric("Recall", "29%")
        c4.metric("F1-Score", "37%")

    st.markdown("---")
    st.subheader("Model diagnostics")
    if model_option == "XGBoost":
        feature_names = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s"]
        importances = getattr(xgb_model, "feature_importances_", None)
        if importances is not None and len(importances) == len(feature_names):
            feature_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
            fig = go.Figure(go.Bar(x=feature_df["Importance"], y=feature_df["Feature"],
                                   orientation="h", marker_color="#4ee6ce"))
            style_chart(fig, 340)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance is not available for this model.")
    else:
        st.info("Isolation Forest does not provide native feature_importances_. The reported evaluation metrics are shown above.")

elif page == "Attack Analytics":
    page_header('DATA INTELLIGENCE', 'Attack Analytics', 'Explore the distribution and characteristics of the loaded dataset.')
    sample_df = df.sample(min(5000, len(df)), random_state=42)
    tab1, tab2, tab3 = st.tabs(["Attack Distribution","Correlation Heatmap","Feature Distribution"])
    with tab1:
        attack_counts = df['Label'].value_counts()
        fig, ax = plt.subplots(figsize=(6,4))
        ax.bar(attack_counts.index.astype(str), attack_counts.values, color=["#43d8c6", "#ff697f"][:len(attack_counts)])
        ax.set_title("Attack Distribution")
        st.pyplot(fig)

    with tab2:
        corr = sample_df.select_dtypes(include="number").corr()
        fig, ax = plt.subplots(figsize=(8,5))
        sns.heatmap(corr, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    with tab3:
        feature = st.selectbox("Select Feature",sample_df.columns[:-1])
        fig, ax = plt.subplots(figsize=(8,5))
        sns.histplot(sample_df[feature],bins=50,ax=ax)
        st.pyplot(fig)

#AI model 
elif page == "AI Security Assistant":
    page_header("AI INTELLIGENCE / SECURITY COPILOT", "Security Copilot",
                "Ask about malware, phishing, SQL injection, DDoS, firewall rules, or security best practices.")
    st.markdown('<div class="note">Responses are generated by Phi-3 Mini on the private Ollama EC2 server. Avoid sharing secrets or sensitive production logs.</div>', unsafe_allow_html=True)
    if "cybersoc_messages" not in st.session_state:
        st.session_state.cybersoc_messages = [
            {"role": "assistant", "content": "Hello! I am your cybersecurity assistant. What would you like to investigate?"}
        ]
    for message in st.session_state.cybersoc_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a cybersecurity question...")
    if question:
        st.session_state.cybersoc_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing with Phi-3 Mini..."):
                prompt = (
                    "You are a cybersecurity assistant. Answer only cybersecurity-related questions "
                    "in under 100 words. If a question is unrelated, politely state that you only "
                    "answer cybersecurity questions. Provide safe, defensive guidance.\n"
                    f"Question: {question}"
                )
                try:
                    response = requests.post(
                        OLLAMA_GENERATE_URL,
                        json={
                            "model": "phi3:mini",
                            "prompt": prompt,
                            "stream": False,
                            "keep_alive": "30m",
                            "options": {"num_predict": 150, "num_ctx": 2048, "temperature": 0.3},
                        },
                        timeout=120,
                    )
                    response.raise_for_status()
                    answer = response.json()["response"]
                    st.markdown(answer)
                    st.session_state.cybersoc_messages.append({"role": "assistant", "content": answer})
                except (requests.exceptions.RequestException, ValueError, KeyError) as exc:
                    st.error(f"Could not retrieve an Ollama response: {exc}")
    if st.button("Clear conversation", key="clear_ai_chat"):
        st.session_state.cybersoc_messages = []
        st.rerun()

elif page == "System Architecture":
    page_header("PLATFORM ENGINEERING", "System Architecture",
                "AWS EC2, self-managed Kubernetes, machine learning, and private AI inference.")
    st.markdown('<div class="section-label">Deployment topology</div>', unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a:
        metric_card("CONTROL PLANE", "Kubernetes", "EC2 · 172.31.11.173")
    with b:
        metric_card("WORKER NODE", "Streamlit + ML", "EC2 · 172.31.29.217")
    with c:
        metric_card("AI INFERENCE", "Ollama / Phi-3", "EC2 · 172.31.29.1")
    st.write("")
    st.code("""
Browser
  |
  v
Worker EC2 :32683  -->  Kubernetes NodePort  -->  Streamlit pod :8501
                                                |       |
                                                |       +--> XGBoost / Isolation Forest
                                                |
                                                +--> Private VPC :11434
                                                        |
                                                        v
                                                  Ollama EC2 / Phi-3 Mini

Kubernetes control plane: API server / scheduler / cluster management
""", language="text")
    st.markdown('<div class="section-label">Detection workflow</div>', unsafe_allow_html=True)
    st.code("""
CICIDS2017 dataset --> Data preprocessing --> XGBoost + Isolation Forest
Security log input --> Keyword / IOC extraction --> Threat score / recommendations
Security questions / threat summaries --> Ollama Phi-3 Mini --> Streamlit UI
""", language="text")
    st.markdown('<div class="note">Ollama is deployed on a separate EC2 instance, not as a Kubernetes pod. The AI API should remain restricted to the Kubernetes nodes through its AWS security group.</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Technology stack</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Component":["UI","Machine learning","AI inference","Orchestration","Networking","Cloud"],
        "Technology":["Streamlit + Plotly","XGBoost + Isolation Forest","Ollama + Phi-3 Mini",
                      "kubeadm Kubernetes","Private VPC + NodePort","AWS EC2"]}),
        use_container_width=True, hide_index=True)
