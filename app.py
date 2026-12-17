
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Penguin Species Prediction",
    page_icon="🐧",
    layout="wide"
)

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# Sidebar
with st.sidebar:
    st.title("🐧 Penguin ML")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Prediction", "About Model"]
    )

    st.divider()
    st.caption("Machine Learning Project")

# Prediction page
if page == "Prediction":

    st.title("Penguin Species Prediction")
    st.write("Predict penguin species using machine learning.")

    st.divider()

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "KNN")
    col2.metric("Neighbors", "5")
    col3.metric("Features", "4")

    st.divider()

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Penguin Measurements")

        with st.form("penguin_form"):

            bill_length = st.number_input(
                "Bill Length (mm)",
                min_value=20.0,
                max_value=70.0,
                value=45.0
            )

            bill_depth = st.number_input(
                "Bill Depth (mm)",
                min_value=10.0,
                max_value=25.0,
                value=17.0
            )

            flipper_length = st.number_input(
                "Flipper Length (mm)",
                min_value=150.0,
                max_value=250.0,
                value=200.0
            )

            body_mass = st.number_input(
                "Body Mass (g)",
                min_value=2500.0,
                max_value=6500.0,
                value=4000.0
            )

            submitted = st.form_submit_button(
                "Predict Species",
                use_container_width=True
            )

    with right:
        st.subheader("Prediction Result")

        if submitted:

            input_data = pd.DataFrame([{
                "bill_length_mm": bill_length,
                "bill_depth_mm": bill_depth,
                "flipper_length_mm": flipper_length,
                "body_mass_g": body_mass
            }])

            prediction = model.predict(input_data)[0]

            st.success("Prediction Completed")

            st.markdown(f"## 🐧 {prediction}")

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                results = pd.DataFrame({
                    "Species": model.classes_,
                    "Probability": probabilities
                })

                st.write("### Prediction Probability")

                st.bar_chart(
                    results.set_index("Species")
                )

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

        else:
            st.info(
                "Enter penguin measurements and click "
                "Predict Species."
            )

# About page
else:
    st.title("About This Project")

    st.write("""
    This application predicts penguin species using
    a K-Nearest Neighbors classification model.

    **Model:** K-Nearest Neighbors

    **Number of Neighbors:** 5

    **Input Features:**
    - Bill Length
    - Bill Depth
    - Flipper Length
    - Body Mass

    **Output:** Penguin Species
    """)

st.divider()
st.caption("Penguin Species Prediction | Built with Streamlit")
