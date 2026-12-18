
import sys
import platform
from pathlib import Path

# TensorFlow compatibility fix for Intel Macs
if sys.platform == "darwin" and platform.machine() == "x86_64":
    import setuptools

import numpy as np
import tensorflow as tf
from PIL import Image

from src.data import CLASS_NAMES, IMG_SIZE, preprocess_image


def prepare_image(image):
    """Prepare an uploaded image for CNN prediction."""

    # Ensure the image has three colour channels
    image = image.convert("RGB")

    # Convert the image to a NumPy array
    image_array = np.asarray(image)

    # Reuse the existing preprocessing function
    processed_image = preprocess_image(image_array, IMG_SIZE)

    # Add the batch dimension
    processed_image = tf.expand_dims(processed_image, axis=0)

    return processed_image


# Human-readable classification labels
LABEL_DETAILS = {
    "Pepper__bell___Bacterial_spot": ("Bell Pepper", "Bacterial Spot"),
    "Pepper__bell___healthy": ("Bell Pepper", "Healthy"),

    "Potato___Early_blight": ("Potato", "Early Blight"),
    "Potato___Late_blight": ("Potato", "Late Blight"),
    "Potato___healthy": ("Potato", "Healthy"),

    "Tomato_Bacterial_spot": ("Tomato", "Bacterial Spot"),
    "Tomato_Early_blight": ("Tomato", "Early Blight"),
    "Tomato_Late_blight": ("Tomato", "Late Blight"),
    "Tomato_Leaf_Mold": ("Tomato", "Leaf Mold"),
    "Tomato_Septoria_leaf_spot": ("Tomato", "Septoria Leaf Spot"),
    "Tomato_Spider_mites_Two_spotted_spider_mite": (
        "Tomato", "Two-Spotted Spider Mite"
    ),
    "Tomato__Target_Spot": ("Tomato", "Target Spot"),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": (
        "Tomato", "Yellow Leaf Curl Virus"
    ),
    "Tomato__Tomato_mosaic_virus": ("Tomato", "Mosaic Virus"),
    "Tomato_healthy": ("Tomato", "Healthy")
}


def get_label_details(class_index):
    """Convert a predicted class index into readable information."""

    if not 0 <= class_index < len(CLASS_NAMES):
        raise ValueError("Invalid classification index.")

    label = CLASS_NAMES[class_index]

    plant, disease = LABEL_DETAILS[label]

    health_status = "Healthy" if disease == "Healthy" else "Diseased"

    return {
        "label": label,
        "plant": plant,
        "disease": disease,
        "health_status": health_status
    }


# Default CNN model location
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "plant_disease_model_cnn.keras"


def load_model(model_path=MODEL_PATH):
    """Load the trained CNN model."""

    model_path = Path(model_path)

    # Check whether the trained model exists
    if not model_path.is_file():
        raise FileNotFoundError(
            f"CNN model not found: {model_path}"
        )

    # Load the trained model for prediction
    model = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    return model


def predict_image(model, image):
    """Predict the plant disease from an uploaded image."""

    # Prepare the image for the CNN
    processed_image = prepare_image(image)

    # Generate model predictions
    predictions = np.asarray(
        model.predict(processed_image, verbose=0)
    )

    # Validate the model output
    if predictions.shape != (1, len(CLASS_NAMES)):
        raise ValueError("Unexpected model output shape.")

    probabilities = predictions[0]

    # Validate prediction probabilities
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(probabilities.sum(), 1.0, atol=1e-4)
    ):
        raise ValueError("Invalid prediction probabilities.")

    # Identify the most likely classification
    class_index = int(np.argmax(probabilities))

    # Extract model confidence
    confidence = float(probabilities[class_index])

    # Retrieve readable classification details
    result = get_label_details(class_index)

    # Add confidence to the result
    result["confidence"] = confidence

    return result


