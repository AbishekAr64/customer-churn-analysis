"""Churn risk web app.  Run:  streamlit run app.py"""
import streamlit as st

from churn_model import ADDONS, train

st.set_page_config(page_title="Customer churn risk", layout="wide")

LABELS = {
    "tenure": "Time as a customer", "SeniorCitizen": "Senior citizen", "Partner": "Partner",
    "Dependents": "Dependents", "PhoneService": "Phone service",
    "MultipleLines": "Multiple phone lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train()


def yes_no(value):
    return "Yes" if value else "No"


def describe(feature, customer):
    value = customer[feature]
    if feature == "tenure":
        value = f"{value} month{'' if value == 1 else 's'}"
    return f"{LABELS[feature]}: {value}"


model = get_model()

st.title("Customer churn risk")
st.write("Enter a telecom customer's details to estimate how likely they are to leave.")

form, result = st.columns([1, 1], gap="large")

with form:
    st.subheader("Customer")
    customer = {}
    customer["tenure"] = st.slider("Months as a customer", 0, 72, 6)
    customer["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    customer["PaymentMethod"] = st.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)"])
    customer["InternetService"] = st.selectbox(
        "Internet service", ["Fiber optic", "DSL", "No"],
        format_func=lambda v: "No internet" if v == "No" else v)

    no_internet = customer["InternetService"] == "No"
    chosen = st.multiselect("Internet add-ons", ADDONS, format_func=LABELS.get,
                            disabled=no_internet,
                            placeholder="Needs internet service" if no_internet else "None")
    for addon in ADDONS:
        customer[addon] = yes_no(addon in chosen and not no_internet)

    left, right = st.columns(2)
    with left:
        phone = st.checkbox("Phone service", value=True)
        lines = st.checkbox("Multiple phone lines", disabled=not phone)
        paperless = st.checkbox("Paperless billing", value=True)
    with right:
        senior = st.checkbox("Senior citizen")
        partner = st.checkbox("Has a partner")
        dependents = st.checkbox("Has dependents")
    customer.update(
        PhoneService=yes_no(phone), MultipleLines=yes_no(phone and lines),
        PaperlessBilling=yes_no(paperless), SeniorCitizen=yes_no(senior),
        Partner=yes_no(partner), Dependents=yes_no(dependents))

with result:
    risk = model.predict(customer)
    average = model.average_rate
    level = "High" if risk >= 0.5 else "Above average" if risk >= average else "Below average"

    st.subheader("Result")
    st.metric("Estimated chance of leaving", f"{risk:.0%}")
    st.progress(risk)
    st.write(f"**{level} risk.** The average customer's chance is {average:.0%}.")

    reasons = model.reasons(customer)
    reasons = reasons[reasons.abs() >= 0.1]
    up, down = st.columns(2)
    for col, title, items in (
        (up, "Raising the risk", reasons[reasons > 0]),
        (down, "Lowering the risk", reasons[reasons < 0]),
    ):
        with col:
            st.markdown(f"**{title}**")
            if items.empty:
                st.write("Nothing significant")
            else:
                st.markdown("\n".join(f"- {describe(f, customer)}" for f in items.index[:4]))

    options = model.what_if(customer)
    if options:
        st.markdown("**What could help**")
        st.table([{"Change": label, "Estimated risk": f"{new:.0%}"} for label, new in options[:4]])
        st.caption("Each row changes one thing. These are patterns seen in past customers, "
                   "not proof that the change would keep this customer.")

st.divider()
st.caption(f"Logistic regression trained on the IBM Telco Customer Churn dataset. "
           f"Test AUC {model.test_auc:.2f} on {len(model.test_y):,} customers the model had not seen.")
