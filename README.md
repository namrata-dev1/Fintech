# FinSight AI
### Intelligent Financial Fraud Detection & Investigation Platform

FinSight AI is an analytics-driven financial intelligence platform that combines Data Analytics, Machine Learning, Anomaly Detection, Graph Intelligence, Explainable AI, and Generative AI to identify suspicious financial activities and support evidence-based investigations.

The goal is to move beyond traditional rule-based fraud detection by combining transaction behaviour, predictive modelling, network relationships, and explainable risk insights.

---

## 🎯 Project Objectives

- Analyze financial transaction patterns and identify unusual behaviour.
- Predict potentially fraudulent transactions using machine learning.
- Detect anomalies that traditional supervised models may overlook.
- Discover suspicious relationships between financial entities.
- Explain model predictions through interpretable AI.
- Support investigations using evidence-grounded GenAI.

## 🚀 Core Modules

| Module | Description |
|---|---|
| Financial Analytics | Transaction analysis, behavioural patterns, statistical insights and risk KPIs |
| Fraud Prediction | Supervised ML models for transaction risk classification |
| Anomaly Detection | Unsupervised techniques to identify unusual transaction behaviour |
| Graph Intelligence | Network-based analysis of suspicious entity relationships |
| Explainable AI | SHAP-based model interpretation and risk explanations |
| GenAI Investigation Copilot | Natural-language investigation and evidence-grounded reporting |

## 🧠 Technical Approach

- **Data Analytics:** Exploratory Data Analysis, statistical analysis, feature engineering and transaction KPIs.
- **Machine Learning:** Logistic Regression, Random Forest, XGBoost and other suitable classification models.
- **Anomaly Detection:** Isolation Forest and unsupervised baselines.
- **Graph Analytics:** NetworkX and temporally constrained graph features.
- **Explainability:** SHAP and feature attribution.
- **GenAI:** Retrieval-Augmented Generation (RAG) for evidence-grounded investigation assistance.

## 📊 Datasets

The project uses two independent financial fraud research datasets:

- **IEEE-CIS Fraud Detection:** Transaction and identity data for fraud prediction experiments.
- **IBM AML HI-Small:** Synthetic financial transaction data for anti-money-laundering and graph analysis experiments.

Experiments are kept separate because the datasets represent different financial domains and data structures.

## 📈 Evaluation Strategy

Model performance is evaluated using metrics appropriate for highly imbalanced fraud detection:

- PR-AUC
- Recall at Fixed False Positive Rate
- Precision@K
- F1-score and F2-score
- Probability Calibration
- Brier Score
- Threshold Analysis

Accuracy alone is not treated as the primary measure of fraud detection performance.

## 🏗️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analytics | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Graph Analytics | NetworkX |
| Explainable AI | SHAP |
| Database | PostgreSQL, SQL |
| Backend | FastAPI |
| Frontend | React |
| GenAI | LLMs, RAG |

## 📁 Project Structure

```text
Fintech/
├── configs/
├── data/
├── docs/
├── scripts/
├── sql/
├── src/
│   └── finsight/
│       ├── analytics/
│       ├── data/
│       ├── db/
│       ├── etl/
│       ├── experiments/
│       ├── explain/
│       ├── graph/
│       ├── models/
│       └── validation/
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## 🔬 Research Focus

**Research question:**

Can combining behavioural anomaly detection, graph-based transaction intelligence, and explainable machine learning improve fraud detection while controlling false positives in highly imbalanced financial datasets?

The project emphasizes temporal validation, leakage prevention, model calibration, explainability, and measurable investigation quality.

## 🛣️ Development Roadmap

- [x] Phase 1 — Research Design & System Architecture
- [x] Phase 2 — Data Foundation, ETL & Data Quality
- [x] Phase 3 — Machine Learning, Anomaly Detection & Graph Intelligence
- [ ] Phase 4 — Explainable AI & GenAI Investigation Copilot
- [ ] Phase 5 — Integrated Application & Evaluation

*Roadmap status updated based on verified implementation: Phases 1–3 are complete with 26/26 automated Pytest cases passing; Phases 4–5 remain pending.*

## ⚠️ Disclaimer

FinSight AI is an independent research and portfolio project. Its predictions are risk indicators intended to support investigation, not proof of fraud or financial crime.

---

**Built with Python, Data Analytics, Machine Learning and AI.**
