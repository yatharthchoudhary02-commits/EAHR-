# app.py
# ------------------------------------------------------------------
# Streamlit Cloud dashboard for Employee Attrition analytics & ML
# Tabs:
#   1) Insights (5 complex charts) with global filters:
#        - JobRole multiselect
#        - Satisfaction slider (choose a satisfaction-like column)
#   2) Modeling (DT, RF, GBRT): metrics table, CV, ROC, confusion matrices, feature importances
#   3) Predict: upload new dataset, score with selected model, download results
# ------------------------------------------------------------------

import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

st.set_page_config(page_title="Employee Attrition – Analytics & ML", page_icon="📊", layout="wide")
sns.set_style("whitegrid")

TARGET = "Attrition"
LABEL_MAP = {"No": 0, "Yes": 1}
INV_LABEL = {0: "No", 1: "Yes"}
DROP_COLS = ["EmployeeCount","EmployeeNumber","Over18","StandardHours"]

# -----------------------------
# Utilities
# -----------------------------
def msg_ok(text):
    st.success(text, icon="✅")

def msg_warn(text):
    st.warning(text, icon="⚠️")

@st.cache_data(show_spinner=False)
def load_data(uploaded_file: io.BytesIO | None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        if not os.path.exists("EA.csv"):
            raise FileNotFoundError("EA.csv not found. Upload using the sidebar or place EA.csv in the repo root.")
        df = pd.read_csv("EA.csv")
    return df

def infer_satisfaction_columns(df):
    candidates = [c for c in df.columns if ("Satisfaction" in c) or (c in ["WorkLifeBalance"])]
    numeric_candidates = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
    return numeric_candidates

def apply_global_filters(df, jobroles, sat_col, sat_threshold):
    df2 = df.copy()
    if "JobRole" in df2.columns and jobroles:
        df2 = df2[df2["JobRole"].isin(jobroles)]
    if sat_col and sat_col in df2.columns:
        df2 = df2[df2[sat_col] >= sat_threshold]
    return df2

def prep_xy(df: pd.DataFrame):
    df = df.copy()
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True, errors="ignore")
    if TARGET not in df.columns:
        raise ValueError("Target column 'Attrition' not found.")
    y_raw = df[TARGET].copy()
    X_raw = df.drop(columns=[TARGET])
    X = pd.get_dummies(X_raw, drop_first=True)
    y = y_raw.map(LABEL_MAP)
    return X, y, y_raw, X_raw

def fit_models(X_train, y_train, seed=42):
    models = {
        "Decision Tree (DT)": DecisionTreeClassifier(random_state=seed),
        "Random Forest (RF)": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "Gradient Boosting (GBRT)": GradientBoostingClassifier(random_state=seed),
    }
    for m in models.values():
        m.fit(X_train, y_train)
    return models

def compute_metrics(models, X_train, y_train, X_test, y_test, y_train_raw, y_test_raw, n_splits=5):
    rows, roc_curves, cm_train, cm_test, feat_imps = [], {}, {}, {}, {}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for name, model in models.items():
        yhat_tr = model.predict(X_train)
        yhat_te = model.predict(X_test)
        prob_te = model.predict_proba(X_test)[:,1]

        train_acc = accuracy_score(y_train, yhat_tr)
        test_acc  = accuracy_score(y_test, yhat_te)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, yhat_te, average="binary", pos_label=1, zero_division=0)
        auc = roc_auc_score(y_test, prob_te)

        fpr, tpr, _ = roc_curve(y_test, prob_te)
        roc_curves[name] = (fpr, tpr, auc)

        cm_train[name] = confusion_matrix(y_train_raw.map(LABEL_MAP), yhat_tr, labels=[0,1])
        cm_test[name]  = confusion_matrix(y_test_raw.map(LABEL_MAP),  yhat_te,  labels=[0,1])

        cv_acc = cross_val_score(model, np.vstack((X_train, X_test)), np.hstack((y_train, y_test)),
                                 cv=cv, scoring="accuracy", n_jobs=-1).mean()

        rows.append({
            "Algorithm": name,
            "Training Accuracy": train_acc,
            "Testing Accuracy": test_acc,
            "Precision (test)": prec,
            "Recall (test)": rec,
            "F1-score (test)": f1,
            "AUC": auc,
            "CV-5 Accuracy": cv_acc
        })

        feat_imps[name] = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)

    summary_df = pd.DataFrame(rows).set_index("Algorithm").round(4)
    return summary_df, roc_curves, cm_train, cm_test, feat_imps

def plot_confusion(cm, title, cmap):
    labels = ["No","Yes"]
    fig, ax = plt.subplots(figsize=(4.5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, cbar=False, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    st.pyplot(fig, use_container_width=True)

def plot_feature_importances(ser, title, topn=15):
    fig, ax = plt.subplots(figsize=(7,5))
    ser.head(topn)[::-1].plot(kind="barh", ax=ax, color=sns.color_palette("viridis", n_colors=topn))
    ax.set_title(f"{title} (Top {topn})")
    ax.set_xlabel("Importance"); ax.set_ylabel("Feature")
    st.pyplot(fig, use_container_width=True)

# -----------------------------
# Sidebar – data & global filters
# -----------------------------
st.sidebar.header("📁 Data & Filters")
up = st.sidebar.file_uploader("Upload EA.csv (optional)", type=["csv"])
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.30, 0.05)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

df = load_data(up)
msg_ok(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")

# Global filters
jobroles = []
if "JobRole" in df.columns:
    jobroles = st.sidebar.multiselect("Filter: JobRole (applies to all charts)", sorted(df["JobRole"].dropna().unique().tolist()))

sat_cols = infer_satisfaction_columns(df)
sel_sat_col = None
sat_threshold = None
if sat_cols:
    sel_sat_col = st.sidebar.selectbox("Filter: Satisfaction column", options=sat_cols, index=0)
    mn, mx = float(df[sel_sat_col].min()), float(df[sel_sat_col].max())
    default = mn
    sat_threshold = st.sidebar.slider("Minimum satisfaction (applies to all charts)", mn, mx, default, step=(mx-mn)/10 if mx>mn else 1.0)

df_filtered = apply_global_filters(df, jobroles, sel_sat_col, sat_threshold)

# Prepare X/y once for model & predict tabs
X, y, y_raw, X_raw = prep_xy(df)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
    X, y, y_raw, test_size=test_size, random_state=seed, stratify=y
)

st.session_state["X_columns"] = list(X.columns)

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3 = st.tabs(["📊 Insights", "🤖 Modeling", "🔮 Predict"])

# =============================
# TAB 1 – INSIGHTS (5 charts)
# =============================
with tab1:
    st.subheader("Insights Dashboard")
    st.caption("Global filters (JobRole, Satisfaction) are applied to all charts below.")

    if df_filtered.empty:
        msg_warn("No data after filters. Adjust filters in the sidebar.")
    else:
        # 1) Attrition rate by JobRole
        if "JobRole" in df_filtered.columns and TARGET in df_filtered.columns:
            st.markdown("**1) Attrition rate by JobRole**")
            group = df_filtered.groupby(["JobRole", TARGET]).size().reset_index(name="count")
            total = group.groupby("JobRole")["count"].transform("sum")
            group["rate"] = group["count"] / total
            fig, ax = plt.subplots(figsize=(8,4))
            sns.barplot(data=group, x="JobRole", y="rate", hue=TARGET, ax=ax)
            ax.set_ylabel("Proportion"); ax.set_xlabel("JobRole")
            ax.set_title("Proportion of Attrition by JobRole")
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig, use_container_width=True)

        # 2) Income distributions by Attrition (box)
        if "MonthlyIncome" in df_filtered.columns and TARGET in df_filtered.columns:
            st.markdown("**2) Monthly income vs Attrition**")
            fig, ax = plt.subplots(figsize=(7,4))
            sns.boxplot(data=df_filtered, x=TARGET, y="MonthlyIncome", ax=ax)
            ax.set_title("Monthly Income distribution by Attrition")
            st.pyplot(fig, use_container_width=True)

        # 3) Overtime vs Attrition heatmap within JobRole
        if "OverTime" in df_filtered.columns and "JobRole" in df_filtered.columns and TARGET in df_filtered.columns:
            st.markdown("**3) OverTime impact by JobRole (Attrition rate heatmap)**")
            pvt = (df_filtered
                   .assign(AttrBin=(df_filtered[TARGET]=="Yes").astype(int))
                   .pivot_table(index="JobRole", columns="OverTime", values="AttrBin", aggfunc="mean"))
            fig, ax = plt.subplots(figsize=(7,5))
            sns.heatmap(pvt, annot=True, fmt=".2f", cmap="Reds", ax=ax)
            ax.set_title("Attrition rate by JobRole × OverTime")
            st.pyplot(fig, use_container_width=True)

        # 4) Attrition vs tenure (YearsAtCompany) – binned line
        if "YearsAtCompany" in df_filtered.columns and TARGET in df_filtered.columns:
            st.markdown("**4) Attrition probability across tenure**")
            tmp = df_filtered.copy()
            tmp["YearsAtCompany_bin"] = pd.cut(tmp["YearsAtCompany"], bins=[-1,1,3,5,10,20,100], labels=["≤1","2-3","4-5","6-10","11-20","20+"])
            rate = (tmp.assign(Attr=(tmp[TARGET]=="Yes").astype(int))
                    .groupby("YearsAtCompany_bin")["Attr"].mean().reset_index())
            fig, ax = plt.subplots(figsize=(7,4))
            sns.lineplot(data=rate, x="YearsAtCompany_bin", y="Attr", marker="o", ax=ax)
            ax.set_ylabel("Attrition rate"); ax.set_xlabel("YearsAtCompany (binned)")
            ax.set_title("Attrition rate across tenure")
            st.pyplot(fig, use_container_width=True)

        # 5) BusinessTravel × WorkLifeBalance heatmap (attrition rate)
        cols_needed = {"BusinessTravel","WorkLifeBalance", TARGET}
        if cols_needed.issubset(set(df_filtered.columns)):
            st.markdown("**5) BusinessTravel × WorkLifeBalance – Attrition rate heatmap**")
            tmp = df_filtered.assign(Attr=(df_filtered[TARGET]=="Yes").astype(int))
            pvt = tmp.pivot_table(index="BusinessTravel", columns="WorkLifeBalance", values="Attr", aggfunc="mean")
            fig, ax = plt.subplots(figsize=(7,5))
            sns.heatmap(pvt, annot=True, fmt=".2f", cmap="YlOrBr", ax=ax)
            ax.set_title("Attrition rate by BusinessTravel × WorkLifeBalance")
            st.pyplot(fig, use_container_width=True)

# =============================
# TAB 2 – MODELING
# =============================
with tab2:
    st.subheader("Modeling: DT, RF, GBRT")
    run_models = st.button("Run / Re-run Models")

    if run_models or ("model_summary" not in st.session_state):
        models = fit_models(X_train, y_train, seed=seed)
        summary_df, roc_data, cm_tr, cm_te, feat_imps = compute_metrics(
            models, X_train, y_train, X_test, y_test, y_train_raw, y_test_raw, n_splits=5
        )
        st.session_state["models"] = models
        st.session_state["model_summary"] = summary_df
        st.session_state["roc_data"] = roc_data
        st.session_state["cm_tr"] = cm_tr
        st.session_state["cm_te"] = cm_te
        st.session_state["feat_imps"] = feat_imps

    summary_df = st.session_state.get("model_summary", None)
    if summary_df is not None:
        st.markdown("**Performance summary**")
        st.dataframe(summary_df, use_container_width=True)

        # ROC
        st.markdown("**ROC curves**")
        fig, ax = plt.subplots(figsize=(6.5,5.5))
        for name, (fpr, tpr, auc) in st.session_state["roc_data"].items():
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
        ax.plot([0,1],[0,1],'k--', label="Chance")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(); ax.set_title("ROC: DT vs RF vs GBRT")
        st.pyplot(fig, use_container_width=True)

        # Confusion matrices
        st.markdown("**Confusion Matrices**")
        for name in st.session_state["models"].keys():
            c1, c2 = st.columns(2)
            with c1:
                plot_confusion(st.session_state["cm_tr"][name], f"{name} – Train", "Greens")
            with c2:
                plot_confusion(st.session_state["cm_te"][name], f"{name} – Test", "Oranges")

        # Feature importances
        st.markdown("**Feature Importances (Top 15)**")
        for name, ser in st.session_state["feat_imps"].items():
            plot_feature_importances(ser, name, topn=15)

        # Recommendation
        best_auc_name = summary_df["AUC"].idxmax()
        st.info(f"Recommended model (by AUC): **{best_auc_name}**")

# =============================
# TAB 3 – PREDICT
# =============================
with tab3:
    st.subheader("Upload new dataset to predict Attrition")
    st.caption("Upload a CSV with the same schema (or superset). We will align columns to training one-hot schema.")
    up_new = st.file_uploader("Upload scoring file", type=["csv"], key="scorefile")

    model_choice = None
    if "models" in st.session_state:
        model_choice = st.selectbox("Select model for scoring", list(st.session_state["models"].keys()))
    else:
        st.warning("Run models in the Modeling tab first.")

    if up_new is not None and model_choice is not None:
        new_df = pd.read_csv(up_new)
        tr_cols = st.session_state.get("X_columns", [])
        if TARGET in new_df.columns:
            new_df = new_df.drop(columns=[TARGET])
        new_X = pd.get_dummies(new_df, drop_first=True)
        for c in tr_cols:
            if c not in new_X.columns:
                new_X[c] = 0
        new_X = new_X[tr_cols]

        model = st.session_state["models"][model_choice]
        prob = model.predict_proba(new_X)[:,1]
        pred = (prob >= 0.5).astype(int)
        out = new_df.copy()
        out["Attrition_Pred"] = [INV_LABEL[i] for i in pred]
        out["Attrition_Prob"] = prob

        st.markdown("**Preview with predictions**")
        st.dataframe(out.head(25), use_container_width=True)

        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions CSV", data=csv, file_name="attrition_scored.csv", mime="text/csv")
    else:
        st.caption("Upload a file and choose a model to generate predictions.")
