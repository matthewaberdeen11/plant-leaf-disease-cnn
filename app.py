
import streamlit as st
from PIL import Image

from src.predict import MODEL_PATH, load_model, predict_image

# Page configuration
st.set_page_config(
    page_title="Leaf Lens | Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)


# Cache the CNN model
@st.cache_resource
def get_cnn_model(model_path, modified_time):
    return load_model(model_path)


# Check model availability
model_available = MODEL_PATH.is_file()

# Sidebar
st.sidebar.title("🌿 Leaf Lens")
st.sidebar.caption("Intelligent Plant Health Analysis")

st.sidebar.divider()

st.sidebar.subheader("About the System")

st.sidebar.write(
    "Leaf Lens is an AI-powered system designed to identify "
    "plant leaf diseases using deep learning."
)

st.sidebar.subheader("Supported Plants")

st.sidebar.write("🍅 Tomato")
st.sidebar.write("🥔 Potato")
st.sidebar.write("🫑 Bell Pepper")

st.sidebar.divider()

st.sidebar.subheader("Image Guidelines")

st.sidebar.markdown("""
- Upload a clear image of a plant leaf.
- Ensure the image has good lighting.
- Avoid blurry images.
- Upload only one plant leaf per image.
- Avoid collages and images containing multiple leaves.
- Use a plain background where possible.
- Use JPG, JPEG or PNG files.
""")

st.sidebar.divider()

st.sidebar.subheader("Model Status")

model_status = st.sidebar.empty()

if model_available:
    model_status.info("CNN model file available")
else:
    model_status.warning("Awaiting CNN integration")

# Main heading
st.title("🌿 Leaf Lens")

st.subheader("AI-Powered Plant Leaf Disease Detection")

st.write(
    "Upload a plant leaf image to identify potential diseases "
    "using a Convolutional Neural Network (CNN)."
)

# Dashboard statistics
stat1, stat2, stat3 = st.columns(3)

with stat1:
    st.metric("Supported Crops", "3")

with stat2:
    st.metric("Classification Categories", "15")

with stat3:
    st.metric("AI Technique", "CNN")

st.divider()

# Main application layout
left_col, right_col = st.columns(2)

image = None
analyze = False
result = None
prediction_error = None

# Image upload section
with left_col:

    st.subheader("Upload Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                uploaded_file.getvalue(),
                caption="Uploaded Plant Leaf",
                width=350
            )

            st.caption(
                f"Image dimensions: {image.width} x "
                f"{image.height} pixels"
            )

            analyze = st.button(
                "Analyze Leaf",
                type="primary",
                use_container_width=True
            )

        except (OSError, ValueError):
            image = None
            st.error(
                "Unable to open the image. "
                "Please upload a valid image."
            )

    else:
        st.info("Upload a plant leaf image to begin.")

# Generate prediction
if analyze and image is not None:

    if not model_available:
        prediction_error = (
            "The CNN model has not been integrated yet."
        )

    else:
        try:
            with st.spinner("Analyzing plant leaf..."):

                model = get_cnn_model(
                    str(MODEL_PATH),
                    MODEL_PATH.stat().st_mtime_ns
                )

                model_status.success("CNN model loaded")

                result = predict_image(model, image)

        except Exception as error:
            prediction_error = (
                "Unable to complete the analysis. "
                "Please check the model and try again."
            )

            print(f"Prediction error: {error}")

# Prediction results section
with right_col:

    st.subheader("Analysis Results")

    with st.container(border=True):

        if image is None:
            st.info("Awaiting image upload.")

        elif prediction_error is not None:

            if not model_available:
                st.warning(prediction_error)
            else:
                st.error(prediction_error)

        elif result is not None:
            st.success("Analysis completed successfully.")

        else:
            st.success("Image uploaded successfully.")

        st.divider()

        if result is not None:

            st.write("**Plant Type**")
            st.write(result["plant"])

            st.write("**Disease Classification**")
            st.write(result["disease"])

            st.write("**Health Status**")

            if result["health_status"] == "Healthy":
                st.success("Healthy")
            else:
                st.warning("Diseased")

            st.write("**Model Confidence**")

            confidence = result["confidence"]

            st.progress(confidence)

            st.caption(
                f"Prediction confidence: {confidence * 100:.2f}%"
            )

        else:

            st.write("**Plant Type**")
            st.write("Not available")

            st.write("**Disease Classification**")
            st.write("Not available")

            st.write("**Health Status**")
            st.write("Not available")

            st.write("**Model Confidence**")
            st.progress(0)
            st.caption("Awaiting model prediction.")

    st.caption(
        "Predictions are intended to assist plant disease "
        "identification and should not replace expert assessment."
    )

st.divider()

# Footer
st.caption(
    "Developed by Team Leaf Lens | "
    "COMP3220 - Principles of Artificial Intelligence | UWI Mona"
)
