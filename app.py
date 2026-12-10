
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from predict import load_model, predict_digit


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DigitIQ - Handwritten Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

st.title("🔢 DigitIQ")

st.markdown("### AI-Powered Handwritten Digit Recognition")

st.write(
    "Draw a digit from 0 to 9 and let our MLP neural network recognize it."
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    model = None

    st.error(
        f"Could not load the trained model: {e}"
    )


# ==========================================
# 3. DISPLAY MODEL INFORMATION
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Architecture",
        "MLP"
    )

with col2:
    st.metric(
        "Test Accuracy",
        "97.66%"
    )

with col3:
    st.metric(
        "Number of Classes",
        "10"
    )

st.divider()


# ==========================================
# 4. DRAWING CANVAS
# ==========================================

st.subheader("✍️ Draw Your Digit")

st.write(
    "Use your mouse to draw a number between 0 and 9."
)

col1, col2 = st.columns(2)


with col1:

    canvas_result = st_canvas(

        fill_color="rgba(0, 0, 0, 0)",

        stroke_width=18,

        stroke_color="#FFFFFF",

        background_color="#000000",

        height=280,

        width=280,

        drawing_mode="freedraw",

        return_image_data=True,

        key="digit_canvas"

    )

    recognize_button = st.button(

        "🔍 Recognize Digit",

        type="primary",

        use_container_width=True

    )


# ==========================================
# 5. PREDICTION
# ==========================================

with col2:

    st.subheader("🤖 Prediction Result")

    if recognize_button:

        if not model_loaded:

            st.error(
                "Model is not loaded. Please check your model file."
            )

        elif canvas_result.image_data is None:

            st.warning(
                "Please draw a digit first."
            )

        else:

            # Get prediction from predict.py
            result = predict_digit(
                canvas_result.image_data,
                model
            )

            # Check whether the canvas is empty
            if result is None:

                st.warning(
                    "The canvas is empty. Please draw a digit."
                )

            else:

                # Display processed 28x28 image
                input_tensor = result["input_tensor"]

                st.image(

                    input_tensor[0, 0].detach().cpu().numpy(),

                    caption="Processed 28 × 28 MNIST Image",

                    width=180,

                    clamp=True

                )

                # Extract prediction results
                predicted_digit = result["predicted_digit"]

                confidence = result["confidence"]

                probability_array = result["probabilities"]


                # Display predicted digit
                st.success(
                    f"Predicted Digit: {predicted_digit}"
                )


                # Display confidence
                st.metric(

                    "Confidence",

                    f"{confidence:.2f}%"

                )


                # Display prediction probabilities
                st.write(
                    "### Prediction Probabilities"
                )

                for digit, probability in enumerate(probability_array):

                    st.write(
                        f"Digit {digit}: {probability * 100:.2f}%"
                    )

                    st.progress(
                        float(probability)
                    )


# ==========================================
# 6. FOOTER
# ==========================================

st.divider()

st.markdown(

    """
    <div style="text-align: center;">

        <p><b>DigitIQ</b> | Handwritten Digit Recognition</p>

        <p>Built with Python, PyTorch, MNIST and Streamlit</p>

    </div>
    """,

    unsafe_allow_html=True

)
