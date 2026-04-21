import os
import json
import joblib
import pandas as pd
import streamlit as st


def get_distance_category(distance: float) -> str:
    if distance <= 1000:
        return "short"
    if distance <= 5000:
        return "medium"
    if distance <= 10000:
        return "long"
    return "very_long"


def get_risk_level(prob: float) -> str:
    if prob > 0.75:
        return "High"
    if prob > 0.45:
        return "Medium"
    return "Low"


def get_model_confidence(prob: float) -> str:
    if prob >= 0.85 or prob <= 0.15:
        return "High"
    if prob >= 0.65 or prob <= 0.35:
        return "Medium"
    return "Low"


def get_route_risk(route_risk_map: dict, origin: str, destination: str) -> float:
    key = f"{origin}|{destination}"
    return float(route_risk_map.get(key, 0.5))


def explain_prediction(
    weather: str,
    geo: float,
    lead_time: int,
    carrier: float,
    route_risk: float,
    distance: float,
    delay_pred: float,
) -> list[str]:
    reasons = []

    if weather in ["Hurricane", "Storm"]:
        reasons.append("Extreme weather strongly increased disruption risk.")
    elif weather in ["Rain", "Fog"]:
        reasons.append("Current weather conditions may slow shipment movement.")

    if geo > 7:
        reasons.append("High geopolitical risk significantly increased route uncertainty.")
    elif geo > 4:
        reasons.append("Moderate geopolitical risk contributed to disruption probability.")

    if lead_time > 20:
        reasons.append("Long lead time increased exposure to disruptions.")
    elif lead_time > 10:
        reasons.append("Moderate lead time slightly increased operational risk.")

    if carrier < 0.6:
        reasons.append("Low carrier reliability increased shipment instability.")
    elif carrier > 0.85:
        reasons.append("Strong carrier reliability helped reduce part of the risk.")

    if route_risk > 0.7:
        reasons.append("Historical data shows this route has a high disruption rate.")
    elif route_risk > 0.5:
        reasons.append("This route has moderate historical disruption risk.")

    if distance > 10000:
        reasons.append("Long travel distance added logistics complexity.")

    if delay_pred > 10:
        reasons.append("Predicted delay duration is high, which supports the disruption warning.")
    elif delay_pred > 5:
        reasons.append("Predicted delay duration indicates moderate shipment risk.")

    if not reasons:
        reasons.append("Input conditions appear stable, so overall disruption risk remained low.")

    return reasons


def get_recommendations(
    prob: float,
    delay_pred: float,
    weather: str,
    geo: float,
    lead_time: int,
    carrier: float,
    route_risk: float,
) -> list[tuple[str, str]]:
    recs = []

    if weather in ["Hurricane", "Storm"]:
        recs.append(("Critical", "Delay shipment or choose an alternate route due to severe weather."))

    if geo > 7:
        recs.append(("Critical", "Avoid high-risk geopolitical corridors and consider rerouting."))

    if lead_time > 20 or delay_pred > 10:
        recs.append(("Advisory", "Dispatch earlier or split the shipment into smaller batches."))

    if carrier < 0.6:
        recs.append(("Advisory", "Assign a more reliable carrier to reduce operational risk."))

    if route_risk > 0.7:
        recs.append(("Advisory", "Monitor this route closely and prepare contingency plans."))

    if prob > 0.8:
        recs.append(("Critical", "Escalate this shipment for manual review by the operations team."))

    if 0.45 < prob <= 0.8:
        recs.append(("Informational", "Track shipment progress more frequently until delivery stabilizes."))

    if not recs:
        recs.append(("Informational", "Safe to proceed under current conditions."))

    return recs


def show_recommendation(priority: str, text: str) -> None:
    if priority == "Critical":
        st.error(f"🔴 {priority}: {text}")
    elif priority == "Advisory":
        st.warning(f"🟡 {priority}: {text}")
    else:
        st.info(f"🔵 {priority}: {text}")


def load_feature_importance(base_dir: str) -> pd.DataFrame | None:
    feature_path = os.path.join(base_dir, "models", "feature_importance.csv")
    if os.path.exists(feature_path):
        try:
            return pd.read_csv(feature_path)
        except Exception:
            return None
    return None


st.set_page_config(page_title="Supply Chain Risk Intelligence System", layout="wide")
st.title(" AI Supply Chain Risk Intelligence System ")
st.caption("Predict shipment disruption risk, estimate expected delay, explain key drivers, and recommend actions.")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSIFIER_PATH = os.path.join(BASE_DIR, "models", "final_classifier.pkl")
REGRESSOR_PATH = os.path.join(BASE_DIR, "models", "final_regressor.pkl")
ROUTE_RISK_PATH = os.path.join(BASE_DIR, "models", "route_risk_map.json")

try:
    classifier_model = joblib.load(CLASSIFIER_PATH)
except FileNotFoundError:
    st.error(f"Classifier model not found at: {CLASSIFIER_PATH}")
    st.stop()

try:
    regressor_model = joblib.load(REGRESSOR_PATH)
except FileNotFoundError:
    st.error(f"Regressor model not found at: {REGRESSOR_PATH}")
    st.stop()

if os.path.exists(ROUTE_RISK_PATH):
    with open(ROUTE_RISK_PATH, "r", encoding="utf-8") as f:
        route_risk_map = json.load(f)
else:
    route_risk_map = {}
    st.warning("route_risk_map.json not found. Using default fallback route risk = 0.50")

st.sidebar.header("Demo Scenarios")

demo_choice = st.sidebar.selectbox(
    "Choose a demo scenario",
    ["Custom Input", "Low Risk Demo", "Medium Risk Demo", "High Risk Demo"]
)

demo_values = {
    "Custom Input": {
        "origin": "Singapore",
        "destination": "Los Angeles",
        "transport": "Air",
        "product": "Electronics",
        "distance": 3000,
        "weight": 30.0,
        "fuel": 90.0,
        "geo": 2.0,
        "weather": "Clear",
        "carrier": 0.90,
        "lead_time": 5,
    },
    "Low Risk Demo": {
        "origin": "Singapore",
        "destination": "Los Angeles",
        "transport": "Air",
        "product": "Electronics",
        "distance": 3000,
        "weight": 30.0,
        "fuel": 90.0,
        "geo": 2.0,
        "weather": "Clear",
        "carrier": 0.90,
        "lead_time": 5,
    },
    "Medium Risk Demo": {
        "origin": "Dubai",
        "destination": "Hamburg",
        "transport": "Sea",
        "product": "Automotive",
        "distance": 7000,
        "weight": 80.0,
        "fuel": 110.0,
        "geo": 5.0,
        "weather": "Rain",
        "carrier": 0.70,
        "lead_time": 12,
    },
    "High Risk Demo": {
        "origin": "Busan",
        "destination": "Rotterdam",
        "transport": "Sea",
        "product": "Perishables",
        "distance": 12000,
        "weight": 150.0,
        "fuel": 130.0,
        "geo": 8.0,
        "weather": "Hurricane",
        "carrier": 0.50,
        "lead_time": 25,
    },
}

preset = demo_values[demo_choice]

st.header("Enter Shipment Details")

col1, col2 = st.columns(2)

with col1:
    origin = st.selectbox(
        "Origin Port",
        ["Singapore", "Busan", "Shanghai", "Dubai", "Antwerp"],
        index=["Singapore", "Busan", "Shanghai", "Dubai", "Antwerp"].index(preset["origin"])
    )

    destination = st.selectbox(
        "Destination Port",
        ["Los Angeles", "Hamburg", "Marseille", "Rotterdam", "Singapore", "Busan", "Shanghai", "Dubai", "Antwerp"],
        index=["Los Angeles", "Hamburg", "Marseille", "Rotterdam", "Singapore", "Busan", "Shanghai", "Dubai", "Antwerp"].index(preset["destination"])
    )

    transport = st.selectbox(
        "Transport Mode",
        ["Air", "Sea", "Rail", "Road"],
        index=["Air", "Sea", "Rail", "Road"].index(preset["transport"])
    )

    product = st.selectbox(
        "Product Category",
        ["Electronics", "Automotive", "Textiles", "Perishables", "Pharmaceuticals"],
        index=["Electronics", "Automotive", "Textiles", "Perishables", "Pharmaceuticals"].index(preset["product"])
    )

with col2:
    distance = st.number_input("Distance (km)", min_value=0, max_value=20000, value=int(preset["distance"]))
    weight = st.number_input("Weight (MT)", min_value=0.0, max_value=1000.0, value=float(preset["weight"]))
    fuel = st.number_input("Fuel Price Index", min_value=0.0, max_value=200.0, value=float(preset["fuel"]))
    geo = st.slider("Geopolitical Risk Score", min_value=0.0, max_value=10.0, value=float(preset["geo"]))

weather = st.selectbox(
    "Weather Condition",
    ["Clear", "Rain", "Fog", "Storm", "Hurricane"],
    index=["Clear", "Rain", "Fog", "Storm", "Hurricane"].index(preset["weather"])
)

carrier = st.slider(
    "Carrier Reliability Score",
    min_value=0.0,
    max_value=1.0,
    value=float(preset["carrier"])
)

lead_time = st.number_input("Lead Time (Days)", min_value=0, max_value=100, value=int(preset["lead_time"]))

if st.button("Predict"):
    route_risk = get_route_risk(route_risk_map, origin, destination)

    input_data = {
        "Origin_Port": origin,
        "Destination_Port": destination,
        "Transport_Mode": transport,
        "Product_Category": product,
        "Distance_km": distance,
        "Weight_MT": weight,
        "Fuel_Price_Index": fuel,
        "Geopolitical_Risk_Score": geo,
        "Weather_Condition": weather,
        "Carrier_Reliability_Score": carrier,
        "Lead_Time_Days": lead_time,
        "route_risk": route_risk,
        "distance_category": get_distance_category(distance),
    }

    df_input = pd.DataFrame([input_data])

    try:
        prob = float(classifier_model.predict_proba(df_input)[:, 1][0])
        pred = int(prob > 0.4)
        delay_pred = float(regressor_model.predict(df_input)[0])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    risk = get_risk_level(prob)
    confidence = get_model_confidence(prob)

    explanations = explain_prediction(
        weather=weather,
        geo=geo,
        lead_time=lead_time,
        carrier=carrier,
        route_risk=route_risk,
        distance=distance,
        delay_pred=delay_pred,
    )

    recommendations = get_recommendations(
        prob=prob,
        delay_pred=delay_pred,
        weather=weather,
        geo=geo,
        lead_time=lead_time,
        carrier=carrier,
        route_risk=route_risk,
    )

    st.subheader("📊 Prediction Summary")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Disruption Probability", f"{prob:.2%}")
    with m2:
        st.metric("Expected Delay (Days)", f"{delay_pred:.1f}")
    with m3:
        st.metric("Historical Route Risk", f"{route_risk:.2f}")
    with m4:
        st.metric("Model Confidence", confidence)

    st.progress(min(max(prob, 0.0), 1.0))

    if pred == 1:
        st.error(f"⚠️ Final Prediction: Disruption Likely ({prob:.2f})")
    else:
        st.success(f"✅ Final Prediction: No Disruption ({prob:.2f})")

    if risk == "High":
        st.error("🔴 Risk Level: High")
    elif risk == "Medium":
        st.warning("🟡 Risk Level: Medium")
    else:
        st.success("🟢 Risk Level: Low")

    st.subheader("🧭 Route Intelligence")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.write(f"**Route:** {origin} → {destination}")
    with r2:
        st.write(f"**Distance Category:** {get_distance_category(distance)}")
    with r3:
        st.write(f"**Transport Mode:** {transport}")

    st.subheader("🔍 Why this prediction?")
    for reason in explanations:
        st.write(f"- {reason}")

    st.subheader("🧠 Recommendations")
    for priority, rec in recommendations:
        show_recommendation(priority, rec)

    with st.expander("📦 Shipment Input Summary"):
        st.write(pd.DataFrame([input_data]))

    feature_importance_df = load_feature_importance(BASE_DIR)
    if feature_importance_df is not None and not feature_importance_df.empty:
        st.subheader("📈 Global Feature Importance")
        plot_df = feature_importance_df.head(10).copy()
        st.bar_chart(plot_df.set_index("feature"))

st.markdown("---")
st.caption("Built with Streamlit, scikit-learn, and FastAPI-ready ML architecture.")