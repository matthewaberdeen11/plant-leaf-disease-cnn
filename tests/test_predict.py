
import unittest
from unittest.mock import Mock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from src.predict import (
    CLASS_NAMES,
    LABEL_DETAILS,
    prepare_image,
    get_label_details,
    load_model,
    predict_image
)


class TestPrediction(unittest.TestCase):

    def setUp(self):
        self.image = Image.new("RGB", (200, 200), "white")

    def test_image_shape(self):
        result = prepare_image(self.image)
        self.assertEqual(tuple(result.shape), (1, 128, 128, 3))

    def test_image_normalization(self):
        result = prepare_image(self.image).numpy()
        self.assertAlmostEqual(float(result.min()), 1.0)
        self.assertAlmostEqual(float(result.max()), 1.0)

        black_image = Image.new("RGB", (200, 200), "black")
        result = prepare_image(black_image).numpy()
        self.assertAlmostEqual(float(result.max()), 0.0)

    def test_image_data_type(self):
        result = prepare_image(self.image)
        self.assertEqual(result.dtype.name, "float32")

    def test_grayscale_image(self):
        image = Image.new("L", (100, 100))
        result = prepare_image(image)
        self.assertEqual(tuple(result.shape), (1, 128, 128, 3))

    def test_rgba_image(self):
        image = Image.new("RGBA", (100, 100))
        result = prepare_image(image)
        self.assertEqual(tuple(result.shape), (1, 128, 128, 3))

    def test_classification_count(self):
        self.assertEqual(len(CLASS_NAMES), 15)

    def test_label_mapping(self):
        self.assertEqual(set(CLASS_NAMES), set(LABEL_DETAILS))

        for index in range(len(CLASS_NAMES)):
            result = get_label_details(index)
            self.assertEqual(result["label"], CLASS_NAMES[index])
            self.assertIn(result["plant"], [
                "Bell Pepper", "Potato", "Tomato"
            ])

    def test_healthy_classification(self):
        result = get_label_details(14)
        self.assertEqual(result["plant"], "Tomato")
        self.assertEqual(result["health_status"], "Healthy")

    def test_diseased_classification(self):
        result = get_label_details(2)
        self.assertEqual(result["disease"], "Early Blight")
        self.assertEqual(result["health_status"], "Diseased")

    def test_invalid_class_index(self):
        with self.assertRaises(ValueError):
            get_label_details(-1)

        with self.assertRaises(ValueError):
            get_label_details(15)

    def test_missing_model(self):
        with TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.keras"

            with self.assertRaises(FileNotFoundError):
                load_model(missing_path)

    def test_mock_prediction(self):
        model = Mock()

        probabilities = np.zeros((1, 15))
        probabilities[0, 2] = 0.95
        probabilities[0, 4] = 0.05

        model.predict.return_value = probabilities

        result = predict_image(model, self.image)

        self.assertEqual(result["plant"], "Potato")
        self.assertEqual(result["disease"], "Early Blight")
        self.assertEqual(result["health_status"], "Diseased")
        self.assertAlmostEqual(result["confidence"], 0.95)

    def test_invalid_prediction_shape(self):
        model = Mock()
        model.predict.return_value = np.zeros((1, 10))

        with self.assertRaises(ValueError):
            predict_image(model, self.image)

    def test_invalid_probabilities(self):
        model = Mock()
        model.predict.return_value = np.ones((1, 15))

        with self.assertRaises(ValueError):
            predict_image(model, self.image)


if __name__ == "__main__":
    unittest.main()
