
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/titanic_model.pkl")

model = load_model()

# App heading
st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter passenger details below to predict whether "
    "the passenger would have survived the Titanic disaster."
)

st.divider()

# Passenger input form
with st.form("passenger_form"):

    st.subheader("Passenger Information")

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        sex = st.selectbox(
            "Sex",
            ["male", "female"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=1.0
        )

        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"],
            format_func=lambda x: {
                "S": "Southampton",
                "C": "Cherbourg",
                "Q": "Queenstown"
            }[x]
        )

    with col2:
        sibsp = st.number_input(
            "Siblings / Spouses Aboard",
            min_value=0,
            max_value=10,
            value=0,
            step=1
        )

        parch = st.number_input(
            "Parents / Children Aboard",
            min_value=0,
            max_value=10,
            value=0,
            step=1
        )

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            max_value=1000.0,
            value=32.5,
            step=1.0
        )

        title = st.selectbox(
            "Passenger Title",
            ["Mr", "Miss", "Mrs", "Master", "Rare"]
        )

    # Automatically calculate engineered features
    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0

    st.caption(f"Calculated Family Size: {family_size}")
    st.caption(f"Travelling Alone: {'Yes' if is_alone else 'No'}")

    submitted = st.form_submit_button(
        "Predict Survival",
        use_container_width=True
    )

# Prediction
if submitted:

    input_data = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "Embarked": embarked,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "FamilySize": family_size,
        "IsAlone": is_alone,
        "Title": title
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Passenger Survived")
        else:
            st.error("Passenger Did Not Survive")

    except Exception as e:
        st.error(f"Prediction Error: {e}")

st.divider()
st.caption("Machine Learning Project | Titanic Survival Prediction")
