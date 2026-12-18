import streamlit as st
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Penguin Species Prediction",
    page_icon="🐧",
    layout="wide"
)

# Fallback in case an old model.pkl returns numbers (LabelEncoder sorts alphabetically)
SPECIES_MAP = {0: "Adelie", 1: "Chinstrap", 2: "Gentoo"}
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)


def to_name(label):
    """Convert numeric label (0/1/2) to species name; leave strings unchanged."""
    try:
        return SPECIES_MAP.get(int(label), str(label))
    except (ValueError, TypeError):
        return str(label)


model = load_model()
is_pipeline = isinstance(model, Pipeline)

# Sidebar
with st.sidebar:
    st.title("🐧 Penguin ML")
    st.divider()
    page = st.radio("Navigation", ["Prediction", "About Model"])
    st.divider()
    st.caption("Machine Learning Project")

if page == "Prediction":
    st.title("🐧 Penguin Species Prediction")
    st.write("Enter a penguin's physical measurements to predict its species.")

    if not is_pipeline:
        st.warning(
            "model.pkl is an OLD model (no scaler inside). Predictions will be wrong "
            "(often the same species every time). Re-run the notebook and replace model.pkl."
        )
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Algorithm", "KNN")
    col2.metric("Neighbors", "5")
    col3.metric("Features", "4")
    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Penguin Measurements")
        with st.form("penguin_form"):
            bill_length = st.number_input("Bill Length (mm)", min_value=20.0, max_value=70.0, value=45.0)
            bill_depth = st.number_input("Bill Depth (mm)", min_value=10.0, max_value=25.0, value=17.0)
            flipper_length = st.number_input("Flipper Length (mm)", min_value=150.0, max_value=250.0, value=200.0)
            body_mass = st.number_input("Body Mass (g)", min_value=2500.0, max_value=6500.0, value=4000.0)
            submitted = st.form_submit_button("Predict Species", use_container_width=True)

    with right:
        st.subheader("Prediction Result")
        if submitted:
            input_data = pd.DataFrame(
                [[bill_length, bill_depth, flipper_length, body_mass]],
                columns=FEATURES,
            )

            try:
                prediction = to_name(model.predict(input_data)[0])
                st.success("Prediction Completed")
                st.markdown("### 🐧 Predicted Penguin Species")
                st.markdown(f"## {prediction} Penguin")

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_data)[0]
                    results = pd.DataFrame({
                        "Species": [f"{to_name(c)} Penguin" for c in model.classes_],
                        "Probability (%)": (probabilities * 100).round(2),
                    })
                    st.write("### Prediction Probability")
                    st.bar_chart(results.set_index("Species")["Probability (%)"])
                    st.dataframe(results, use_container_width=True, hide_index=True)
            except Exception as error:
                st.error(f"Prediction failed: {error}")
        else:
            st.info("Enter all four measurements and click Predict Species.")

else:
    st.title("About This Project")
    st.write("""
    This application predicts penguin species using a K-Nearest Neighbors (KNN) classifier.

    **Algorithm:** K-Nearest Neighbors (KNN)  
    **Number of Neighbors:** 5  
    **Input Features:** Bill Length, Bill Depth, Flipper Length, Body Mass  
    **Possible Species:** Adelie, Chinstrap, Gentoo

    The saved machine-learning Pipeline automatically handles missing-value imputation
    and feature scaling before making a prediction.
    """)

st.divider()
st.caption("Penguin Species Prediction | Built with Python and Streamlit")
