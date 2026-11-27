# NHS 30-Day Emergency Readmissions Predictor

A clinical decision-support and resource allocation tool built on the **NHS Compendium of Emergency Readmissions** dataset. This project combines **Machine Learning (XGBoost)** with **Explainable AI (SHAP)** to evaluate hospital readmission risk, empowering Integrated Care Boards (ICBs) and healthcare analysts with transparent, data-driven insights deployed via an interactive **Streamlit** web application.

---

##  Project Overview

Hospital readmission rates serve as a critical proxy for care quality and resource efficiency within the National Health Service (NHS). This repository implements an end-to-end machine learning pipeline designed to:
1. **Analyze Historical Trends:** Process multi-year emergency readmission cohorts across demographic and operational breakdowns.
2. **Predict Readmission Risk:** Leverage an optimized XGBoost classifier trained on engineered features (`high_readmission_risk`, `observed_to_expected_ratio`, and `high_volume_provider flags`).
3. **Ensure Clinical Explainability:** Use SHAP (SHapley Additive exPlanations) values to surface key drivers behind model predictions, bridging the gap between black-box ML and clinical interpretability.
4. **Interactive Deployment:** Provide a live web interface for real-time risk scoring and operational planning.

---

##  Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Data Processing & Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, XGBoost
* **Explainable AI:** SHAP (SHapley Additive exPlanations)
* **Web Application:** Streamlit
* **Visualization:** Matplotlib, Seaborn

---

##  Repository Structure

```text
hospital-readmission-predictor/
├── app.py                      # Interactive Streamlit web application
├── models/
│   └── xgb_readmission_model.pkl # Trained XGBoost pipeline (serialized via joblib)
├── notebooks/
│   ├── eda.ipynb               # Exploratory data analysis, modeling, and evaluation
│   └── shap_summary.png        # Generated SHAP summary plot for model interpretability
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
