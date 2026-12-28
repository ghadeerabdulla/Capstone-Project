import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score
from pathlib import Path

st.set_page_config(page_title="SFO Passenger Forecast", page_icon="✈️", layout="wide")

st.markdown("""
<style>
.main {background-color:#f5f7fb;}
.block-container {padding-top:2rem; max-width:1150px;}
.hero {padding:28px 32px; border-radius:18px; background:linear-gradient(120deg,#102a43,#176b87); color:white; margin-bottom:22px;}
.hero h1 {color:white; margin:0; font-size:2.2rem;}
.hero p {color:#e1edf5; margin:8px 0 0 0;}
.metric-card {background:white; border:1px solid #e4eaf0; padding:18px; border-radius:14px;}
.stButton>button {background:#087e8b; color:white; border-radius:9px; border:0; padding:0.6rem 1.2rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    path = Path(__file__).with_name("AirTraffic.csv")
    data = pd.read_csv(path)
    data["Activity Period Start Date"] = pd.to_datetime(data["Activity Period Start Date"])
    data["Passenger Count"] = pd.to_numeric(data["Passenger Count"].astype(str).str.replace(",", ""), errors="coerce")
    data["Year"] = data["Activity Period Start Date"].dt.year
    data["Month"] = data["Activity Period Start Date"].dt.month
    data["Operating Airline"] = data["Operating Airline"].replace(
        {"United Airlines - Pre 07/01/2013": "United Airlines"})
    data = data[data["Activity Type Code"] != "Thru / Transit"].copy()
    data = data[data["Year"] >= 2020].copy()
    return data.dropna(subset=["Passenger Count", "Operating Airline", "Activity Type Code",
                               "GEO Summary", "Terminal", "Boarding Area"])

@st.cache_resource
def train_model():
    data = load_data()
    features = data[["Year", "Month", "Operating Airline", "Activity Type Code",
                     "GEO Summary", "Terminal", "Boarding Area"]]
    target = data["Passenger Count"]
    encoded = pd.get_dummies(features, columns=["Operating Airline", "Activity Type Code",
        "GEO Summary", "Terminal", "Boarding Area"], dtype=int)
    encoded["Month_sin"] = np.sin(2 * np.pi * encoded["Month"] / 12)
    encoded["Month_cos"] = np.cos(2 * np.pi * encoded["Month"] / 12)
    season_map = {12:"Winter", 1:"Winter", 2:"Winter", 3:"Spring", 4:"Spring", 5:"Spring",
                  6:"Summer", 7:"Summer", 8:"Summer", 9:"Fall", 10:"Fall", 11:"Fall"}
    encoded["Season"] = features["Month"].map(season_map)
    encoded = pd.get_dummies(encoded, columns=["Season"], dtype=int)
    numeric_cols = ["Year", "Month_sin", "Month_cos"]
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_values = poly.fit_transform(encoded[numeric_cols])
    poly_df = pd.DataFrame(poly_values, columns=poly.get_feature_names_out(numeric_cols),
                           index=encoded.index).drop(columns=numeric_cols)
    encoded = pd.concat([encoded, poly_df], axis=1)
    model = RandomForestRegressor(max_depth=None, min_samples_leaf=1,
                                  n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(encoded, target)
    return model, encoded.columns.tolist(), data, poly

model, model_columns, data, poly = train_model()

st.markdown("""
<div class="hero">
<h1>✈️ SFO Passenger Forecast</h1>
<p>Monthly passenger count estimation for San Francisco International Airport</p>
</div>
""", unsafe_allow_html=True)

st.write("Estimate passenger volume using the project's selected **Regularized Random Forest** model.")
st.info("The model was trained on post-COVID records (January 2020–August 2026) and uses the same feature engineering approach as the project notebook.")

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("Enter flight information")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        year = c1.selectbox("Year", list(range(2020, 2027)), index=6)
        month = c2.selectbox("Month", list(range(1, 13)), index=0,
                             format_func=lambda x: pd.Timestamp(2000, x, 1).strftime("%B"))
        airline = st.selectbox("Operating airline", sorted(data["Operating Airline"].unique()))
        c3, c4 = st.columns(2)
        activity = c3.selectbox("Activity type", sorted(data["Activity Type Code"].unique()))
        geo = c4.selectbox("Flight geography", sorted(data["GEO Summary"].unique()))
        c5, c6 = st.columns(2)
        terminal = c5.selectbox("Terminal", sorted(data["Terminal"].unique()))
        boarding = c6.selectbox("Boarding area", sorted(data["Boarding Area"].unique()))
        submitted = st.form_submit_button("Predict passenger count", use_container_width=True)

with right:
    st.subheader("Prediction")
    if submitted:
        raw = pd.DataFrame([{"Year": year, "Month": month, "Operating Airline": airline,
                             "Activity Type Code": activity, "GEO Summary": geo,
                             "Terminal": terminal, "Boarding Area": boarding}])
        row = pd.get_dummies(raw, columns=["Operating Airline", "Activity Type Code",
            "GEO Summary", "Terminal", "Boarding Area"], dtype=int)
        row["Month_sin"] = np.sin(2 * np.pi * row["Month"] / 12)
        row["Month_cos"] = np.cos(2 * np.pi * row["Month"] / 12)
        season_map = {12:"Winter", 1:"Winter", 2:"Winter", 3:"Spring", 4:"Spring", 5:"Spring",
                      6:"Summer", 7:"Summer", 8:"Summer", 9:"Fall", 10:"Fall", 11:"Fall"}
        row["Season"] = row["Month"].map(season_map)
        row = pd.get_dummies(row, columns=["Season"], dtype=int)
        nums = ["Year", "Month_sin", "Month_cos"]
        pvals = poly.transform(row[nums])
        pdf = pd.DataFrame(pvals, columns=poly.get_feature_names_out(nums), index=row.index).drop(columns=nums)
        row = pd.concat([row, pdf], axis=1)
        row = row.reindex(columns=model_columns, fill_value=0)
        prediction = max(0, float(model.predict(row)[0]))
        st.markdown(f"""<div class="metric-card">
        <div style="color:#526777;font-size:0.95rem;">Estimated passengers</div>
        <div style="font-size:2.5rem;font-weight:750;color:#087e8b;">{prediction:,.0f}</div>
        <div style="color:#526777;">Passengers</div></div>""", unsafe_allow_html=True)
        st.caption("This is a model estimate, not an official airport count.")
        st.write("**Selected details**")
        st.write(f"{airline} · {activity} · {geo}")
        st.write(f"{pd.Timestamp(2000, month, 1).strftime('%B')} {year} · {terminal} · Boarding Area {boarding}")
    else:
        st.markdown('<div class="metric-card">Choose the flight details and click <b>Predict passenger count</b> to see the estimated monthly passenger volume.</div>', unsafe_allow_html=True)

st.divider()
st.subheader("About the selected model")
m1, m2, m3 = st.columns(3)
m1.metric("Testing R²", "0.942")
m2.metric("Testing RMSE", "12,534.75")
m3.metric("Train–test R² gap", "0.033")
st.write("The Regularized Random Forest was selected because it achieved the lowest testing RMSE and highest testing R² among the models compared in the project.")
st.caption("Model evaluation values are taken from the project's notebook. The web app retrains the selected Random Forest configuration on the available post-COVID dataset for deployment.")

with st.expander("Project notes and limitations"):
    st.markdown("""
    - The model uses records from January 2020 onward.
    - Inputs include year, month, operating airline, activity type, domestic/international category, terminal, and boarding area.
    - Holidays, ticket prices, special events, and fuel prices are not included.
    - The notebook used a random train/test split, so future-year prediction may be more difficult than the reported test results suggest.
    - The source dataset currently includes records through August 2026.
    """)
