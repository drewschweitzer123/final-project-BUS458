# -*- coding: utf-8 -*-
"""
BUS 458 (Honors) Final: Loan Approval and Lender Matching Dashboard
Team: Andrew Schweitzer and Joy Weeks
"""

import os
import pickle

import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 0. SETTINGS YOU MAY EDIT
# ---------------------------------------------------------
MODEL_FILE = os.path.join(os.path.dirname(__file__), "my_model.pkl")
CUTOFF = 0.50                      # the cutoff you justified in section 4.4
PAYOUT = {"A": 250, "B": 350, "C": 150}   # payout per approved loan

# FICO group cutoffs (lowest score in each group). Match your notebook.
FICO_BINS = [(800, "excellent"), (740, "very_good"), (670, "good"), (580, "fair"), (0, "poor")]

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Match Dashboard", page_icon="💰", layout="wide")


@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as file:
        return pickle.load(file)


try:
    model = load_model()
except Exception as e:
    st.error(f"Model failed to load: {repr(e)}")
    st.stop()
features = list(model.feature_names_in_)   # the exact columns the model was trained on

# Columns made by get_dummies start with these names
CAT_PREFIXES = ["Reason", "Employment_Status", "Employment_Sector", "Lender",
                "Fico_Score_group", "FICO Score Group", "Ever_Bankrupt_or_Foreclose"]

groups, numeric = {}, []
for col in features:
    prefix = next((p for p in CAT_PREFIXES if col.lower().startswith(p.lower() + "_")), None)
    if prefix:
        groups.setdefault(prefix, []).append((col, col[len(prefix) + 1:]))
    else:
        numeric.append(col)


def norm(text):
    return str(text).lower().replace(" ", "_")


def is_yes(text):
    return norm(text) in ("true", "1", "1.0", "yes")


def baseline_option(prefix, options):
    """get_dummies(drop_first=True) hides one category; add it back as a choice."""
    label = {"Lender": "A", "Employment_Status": "full_time"}.get(prefix, "Other (baseline)")
    return [] if norm(label) in [norm(o) for o in options] else [label]


def fico_group(score):
    for low, name in FICO_BINS:
        if score >= low:
            return name


st.title("Loan Approval and Lender Matching Dashboard")
st.write("BUS 458 Interactive Decision Tool: predict whether an applicant will be approved "
         "and which lender earns the platform the most.")
st.caption("Team: Andrew Schweitzer and Joy Weeks")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
st.subheader("Applicant Profile")
col1, col2, col3 = st.columns(3)
values, choices = {}, {}
used = set()


def number(name, label, lo, hi, start, step):
    if name in numeric:
        values[name] = st.number_input(label, min_value=lo, max_value=hi, value=start, step=step)
        used.add(name)


def dropdown(prefix, label):
    if prefix in groups and prefix not in ("Lender", "Fico_Score_group", "FICO Score Group"):
        options = [opt for _, opt in groups[prefix]]
        choices[prefix] = st.selectbox(label, baseline_option(prefix, options) + options)
        used.add(prefix)


with col1:
    st.markdown("##### Loan & Credit")
    number("Requested_Loan_Amount", "Requested Loan Amount ($)", 1000, 100000, 10000, 500)
    number("Granted_Loan_Amount", "Granted Loan Amount ($)", 0, 100000, 10000, 500)
    if "FICO_score" in numeric:
        values["FICO_score"] = st.slider("FICO Score", 300, 850, 700, 1)
        used.add("FICO_score")
    dropdown("Reason", "Reason for Loan")

with col2:
    st.markdown("##### Employment & Income")
    dropdown("Employment_Status", "Employment Status")
    dropdown("Employment_Sector", "Employment Sector")
    number("Monthly_Gross_Income", "Monthly Gross Income ($)", 0, 30000, 4000, 100)

with col3:
    st.markdown("##### Housing & History")
    number("Monthly_Housing_Payment", "Monthly Housing Payment ($)", 0, 10000, 1200, 50)
    if "Ever_Bankrupt_or_Foreclose" in numeric:
        values["Ever_Bankrupt_or_Foreclose"] = int(st.checkbox("Ever bankrupt or foreclosed"))
        used.add("Ever_Bankrupt_or_Foreclose")
    elif "Ever_Bankrupt_or_Foreclose" in groups:
        choices["Ever_Bankrupt_or_Foreclose"] = "True" if st.checkbox("Ever bankrupt or foreclosed") else "False"
        used.add("Ever_Bankrupt_or_Foreclose")
    # any other numeric column the model uses still gets an input box
    for col in numeric:
        if col not in used:
            values[col] = st.number_input(col.replace("_", " "), value=0.0)

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
def build_row(lender=None):
    """One-row DataFrame in the exact column order the model was trained on."""
    row = {c: 0.0 for c in features}
    row.update({c: float(v) for c, v in values.items()})
    for prefix, items in groups.items():
        if prefix == "Lender":
            picked = lender
        elif prefix.lower().replace(" ", "_") == "fico_score_group":
            picked = fico_group(values["FICO_score"]) if "FICO_score" in values else None
        else:
            picked = choices.get(prefix)
        for col, opt in items:
            if prefix == "Ever_Bankrupt_or_Foreclose":
                row[col] = 1.0 if is_yes(opt) and picked == "True" else 0.0
            else:
                row[col] = 1.0 if picked is not None and norm(opt) == norm(picked) else 0.0
    return pd.DataFrame([row])[features]


def approval_probability(row):
    classes = list(model.classes_)
    return float(model.predict_proba(row)[0][classes.index(1)])


# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

if st.button("Evaluate Application", type="primary", use_container_width=True):
    if "Lender" in groups:
        lender_options = [opt for _, opt in groups["Lender"]]
        lenders = baseline_option("Lender", lender_options) + lender_options
        rows = []
        for lender in lenders:
            p = approval_probability(build_row(lender))
            rows.append({"Lender": lender, "Approval probability": p,
                         "Payout": PAYOUT.get(lender, 0),
                         "Expected revenue": p * PAYOUT.get(lender, 0)})
        results = pd.DataFrame(rows).sort_values("Expected revenue", ascending=False)
        eligible = results[results["Approval probability"] >= CUTOFF]

        if eligible.empty:
            top = results["Approval probability"].max()
            st.error(f"The prediction is: **Denied** 🚫 No lender reaches the {CUTOFF:.0%} cutoff "
                     f"(highest approval probability: {top*100:.1f}%). "
                     "This application is not routed to any lender.")
        else:
            best = eligible.iloc[0]
            st.success(f"The prediction is: **Approved** 💲 Route to **Lender {best['Lender']}**")
            st.write(f"{best['Approval probability']*100:.1f}% approval probability "
                     f"and ${best['Expected revenue']:.2f} expected revenue")
            st.dataframe(results.style.format({"Approval probability": "{:.1%}",
                                               "Payout": "${:,.0f}",
                                               "Expected revenue": "${:,.2f}"}), hide_index=True)
            st.bar_chart(results.set_index("Lender")["Expected revenue"])
    else:
        p = approval_probability(build_row())
        st.write(f"**Approval probability:** {p*100:.1f}%")
        if p >= CUTOFF:
            st.success("The prediction is: **Approved** 💲")
        else:
            st.error("The prediction is: **Denied** 🚫")
