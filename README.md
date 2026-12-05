# CyberSOC

### Cloud-Native Cyber Threat Detection and Monitoring System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?logo=kubernetes&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-EC2-FF9900)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![Ollama](https://img.shields.io/badge/AI-Ollama-black)

## Project Overview

CyberSOC is a cloud-native cybersecurity analytics and monitoring
system that integrates machine learning, security log analysis,
AI-assisted security explanations, container orchestration and
infrastructure observability.

The system uses XGBoost for supervised network threat classification
and Isolation Forest for unsupervised anomaly detection. An interactive
Streamlit dashboard provides network traffic analysis, threat prediction,
model diagnostics and security assistance.

The application is containerised and deployed on a self-managed
Kubernetes cluster hosted on AWS EC2, with Prometheus and Grafana
providing infrastructure and application monitoring.

## Application Screenshots

### CyberSOC Dashboard

![CyberSOC Dashboard](screenshots/dashboard.png)

### Machine Learning Threat Prediction

![ML Prediction](screenshots/ml_prediction.png)

### Security Threat Analysis

![Threat Analysis](screenshots/threat_analysis.png)

### Grafana Infrastructure Monitoring

![Grafana Monitoring](screenshots/grafana_monitoring.png)


## Key Features

### Machine Learning

- Binary network traffic classification using XGBoost.
- Unsupervised anomaly detection using Isolation Forest.
- Dataset cleaning, preprocessing and feature selection.
- Exploratory data analysis and correlation visualisation.
- Attack probability estimation.
- Model evaluation using classification metrics, confusion matrices
  and ROC curves.
- XGBoost feature importance analysis.

### Cybersecurity

- Benign and malicious network traffic classification.
- Rule-based security log analysis.
- Indicators of compromise extraction.
- Heuristic threat scoring and risk categorisation.
- Security recommendations and threat summaries.

### Interactive Dashboard

- CyberSOC overview dashboard.
- Threat analysis.
- ML prediction.
- Model performance and diagnostics.
- Attack analytics.
- AI Security Assistant.
- System architecture visualisation.

### Cloud and DevOps

- AWS EC2 infrastructure.
- Self-managed Kubernetes cluster using kubeadm.
- Container image preparation using Podman.
- containerd container runtime.
- Calico container networking.
- Kubernetes Deployment and NodePort Service.
- Automatic Pod recovery through Kubernetes self-healing.
- Prometheus metrics collection.
- Grafana dashboards and alert rules.

### AI Security Assistant

- Ollama-based language model inference.
- Phi-3 Mini language model.
- Dedicated EC2 instance for AI inference.
- API-based communication over the private AWS network.
- Cybersecurity explanations and security guidance.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | XGBoost, Isolation Forest, scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Frontend | Streamlit |
| Model Persistence | Joblib |
| Cloud Infrastructure | AWS EC2, VPC |
| Containerisation | Podman |
| Container Runtime | containerd |
| Orchestration | Kubernetes, kubeadm |
| Networking | Calico, NodePort |
| Monitoring | Prometheus, Grafana |
| Package Management | Helm |
| AI Inference | Ollama, Phi-3 Mini |
| Version Control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    U[User Browser] --> S[Kubernetes NodePort Service]
    S --> P[Streamlit Application Pod]

    CP[Kubernetes Control Plane] --> W[Worker Node]
    W --> P

    P --> D[Network Traffic Dataset]
    P --> X[XGBoost Classifier]
    P --> I[Isolation Forest]
    P --> L[Rule-Based Log Analysis]
    P --> O[Ollama API - Separate EC2 Instance]
    O --> AI[Phi-3 Mini]

    W --> E[Monitoring Exporters]
    CP --> E
    E --> M[Prometheus]
    M --> G[Grafana]
    G --> A[Monitoring Alert Rules]
```

The infrastructure consists of three AWS EC2 instances:

| Instance | Responsibility |
|---|---|
| Control Plane | Kubernetes cluster management |
| Worker Node | Streamlit application and ML inference |
| Ollama Server | Dedicated language model inference |

## Dataset

The project uses the CICIDS2017 intrusion detection dataset
published by the Canadian Institute for Cybersecurity.

Dataset source:
https://www.unb.ca/cic/datasets/ids-2017.html

### Dataset Preparation

| Stage | Records |
|---|---:|
| Original combined dataset | 2,830,743 |
| Processed dataset | 2,520,798 |
| Deployment dataset | 100,000 |
| Benign deployment records | 70,000 |
| Attack deployment records | 30,000 |

Preprocessing includes missing-value handling, duplicate removal,
numerical conversion and binary label encoding.

The deployment dataset was reduced to improve memory utilisation
and application stability on the Kubernetes worker node.

The 70:30 deployment ratio represents the class distribution,
not the model training and testing split.

Large datasets are excluded from this repository.

## Machine Learning Implementation

### Selected Features

Both network traffic models use four selected features:

- Flow Duration
- Total Fwd Packets
- Total Backward Packets
- Flow Bytes/s

### XGBoost

XGBoost is used for supervised binary classification of network
traffic into benign and attack categories.

| Parameter | Value |
|---|---|
| Number of estimators | 100 |
| Maximum depth | 6 |
| Learning rate | 0.1 |
| Random state | 42 |
| Training split | 80% |
| Testing split | 20% |

### Isolation Forest

Isolation Forest identifies unusual network traffic observations
using an unsupervised anomaly detection approach.

| Parameter | Value |
|---|---|
| Number of estimators | 100 |
| Contamination | 0.1 |
| Random state | 42 |
| Sample size | 100,000 |

Anomaly detection complements supervised classification.
An anomalous observation is not necessarily a malicious attack.

## Model Evaluation

The following results were recorded in the original model
training notebooks.

| Metric | XGBoost | Isolation Forest |
|---|---:|---:|
| Accuracy | 98.99% | 74% |
| Precision (attack class) | 97.70% | 4% |
| Recall (attack class) | 96.28% | 2% |
| F1-score (attack class) | 96.98% | 3% |
| ROC-AUC | 0.9979 | 0.6679 |

XGBoost was evaluated using a held-out test set containing
504,160 records.

Isolation Forest was evaluated on its fitting sample of
100,000 records by comparing anomaly flags with attack labels.
Its results do not represent independent test performance.

The two evaluation methodologies are therefore not directly
comparable.

Confusion matrices, classification reports and ROC curves are
available in the model training notebooks.

The dashboard contains separately reported performance values.
The table above represents the recorded notebook experiments;
the deployed model versions have not been independently matched
to these experiments.

## Repository Structure

```text
CyberSOC/
|
|-- app.py
|-- Preprocessing.ipynb
|-- EDA.ipynb
|-- model_training_xgboost.ipynb
|-- model_training_isolationforest.ipynb
|-- decision_engine.ipynb
|-- log_analyzer.ipynb
|-- xgboost_model.pkl
|-- isolation_forest_model.pkl
|-- Dockerfile
|-- requirements.txt
|-- .dockerignore
|-- .gitignore
|-- README.md
```

## Local Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Narainkarthigeyan/CyberSOC.git
cd CyberSOC
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the CICIDS2017 dataset from its official source.

Refer to Preprocessing.ipynb for dataset preparation.

Place the processed dataset in the project root directory
using the filename expected by app.py, such as final_dataset.csv.

The original notebooks may require adjustments to local
dataset paths.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the application in a browser:

http://localhost:8501

## Ollama Integration

The AI Security Assistant communicates with an Ollama server
through its HTTP API.

An accessible Ollama server with Phi-3 Mini is required for
the AI functionality.

The original cloud deployment uses a dedicated EC2 instance
for AI inference.

The API endpoint must be configured for the environment in
which the application is running.

## Kubernetes Deployment

The application was deployed on a self-managed Kubernetes
cluster hosted on AWS EC2.

| Configuration | Value |
|---|---|
| Kubernetes version | v1.34.13 |
| Cluster setup | kubeadm |
| Control plane nodes | 1 |
| Worker nodes | 1 |
| Container runtime | containerd |
| Container networking | Calico |
| Application deployment | cyber-threat-app |
| Application service | cyber-threat-service |
| Replicas | 1 |
| Service type | NodePort |
| Application container port | 8501 |
| Application NodePort | 32683 |
| Grafana NodePort | 32000 |

### Deployment Workflow

1. Prepare the Streamlit application and trained ML models.
2. Build the application container image using Podman.
3. Export and import the image into containerd.
4. Create the Kubernetes Deployment.
5. Expose the application using a NodePort Service.
6. Configure Prometheus and Grafana.
7. Validate application availability and Pod recovery.

The original deployment uses manually imported container
images rather than an automated CI/CD pipeline.

The Dockerfile reflects the project's container build
configuration and may require its original base image
and dataset files.

## Monitoring and Observability

Prometheus and Grafana were installed using Helm in the
monitoring namespace.

Monitoring includes:

- Kubernetes node health.
- Pod status.
- CPU and memory utilisation.
- Application replica availability.
- Container restarts.
- Application availability.

### Configured Alert Rules

| Alert | Condition |
|---|---|
| CyberSOC - Application Down | Available replicas below 1 |
| CyberSOC - High Memory Usage | Memory usage above 1024 MiB |

## Kubernetes Self-Healing

Application recovery was tested by deliberately deleting
the running application Pod.

```bash
kubectl get pods -o wide
kubectl delete pod -l app=cyber-threat-app
kubectl get pods -w
```

The Kubernetes Deployment automatically created a replacement
Pod, which returned to the Running state.

This demonstrates Pod-level self-healing, not zero-downtime
recovery or node-level high availability.

## Project Limitations

- Dataset-based analysis rather than live packet capture.
- Single control-plane and single worker node.
- Single application replica.
- Manual container image management.
- No automated CI/CD pipeline.
- No Horizontal Pod Autoscaling.
- No Kubernetes Ingress or HTTPS configuration.
- AI functionality depends on Ollama server availability.
- Rule-based log analysis and heuristic risk scores are not
  independently validated ML log classifiers.
- Further independent model evaluation is required.

## Future Enhancements

- Real-time network traffic ingestion.
- Improved anomaly detection and model evaluation.
- Automated CI/CD pipelines.
- Container registry integration.
- Multi-node Kubernetes deployment.
- Horizontal Pod Autoscaling.
- HTTPS and improved access control.
- Automated alert notifications.
- SIEM integration.


CyberSOC — Integrating Machine Learning, Cybersecurity
and Cloud-Native DevOps.
