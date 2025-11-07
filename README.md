# Employee Attrition – Streamlit Dashboard

This Streamlit Cloud app provides:
- **Insights tab** with 5 actionable charts and global filters (JobRole multiselect + satisfaction slider).
- **Modeling tab** to train Decision Tree, Random Forest, and Gradient Boosting with stratified split and 5-fold CV; shows metrics table, ROC, confusion matrices, and feature importances.
- **Predict tab** to upload a CSV, score attrition with the selected model, and download the scored file.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Place `EA.csv` in the same folder (or upload it through the sidebar once the app starts).
