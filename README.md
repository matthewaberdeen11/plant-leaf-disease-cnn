# Leaf Lens - Plant Leaf Disease Detection using a CNN

COMP3220 (Artificial Intelligence) group project, UWI Mona, 2026.
Not for reuse by other students in this course.

## What it does

Leaf Lens is an AI-powered plant leaf disease detection system
that classifies a photo of a single pepper, potato or tomato leaf
into one of 15 classes: a healthy leaf for each crop, or one of
12 disease and pest categories.

A convolutional neural network (CNN) is compared with a logistic
regression baseline, and both are evaluated on laboratory photos
(PlantVillage) and real-world field photos (PlantDoc).

The system includes a Streamlit user interface that allows users
to upload leaf images and view classification results, health
status and model confidence.

## Features

- Interactive web-based user interface.
- Support for JPG, JPEG and PNG images.
- Uploaded image preview and image dimensions.
- Support for tomato, potato and bell pepper leaves.
- Classification across 15 categories.
- Automatic image preprocessing.
- Human-readable classification results.
- Plant health status and model confidence display.
- CNN model caching.
- Missing-model and prediction error handling.
- Automated testing of the prediction module.

## Setup and run

Requires Python 3.12 and Git.

### 1. Clone the repository

```bash
git clone https://github.com/matthewaberdeen11/plant-leaf-disease-cnn.git
cd plant-leaf-disease-cnn
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the datasets (optional for the demo)

The datasets are required for model training and evaluation,
but are not required to run the application with an existing
trained CNN model.

The combined download is approximately 1.6 GB.

```bash
python src/download_data.py
```

If Kaggle asks you to sign in, create a free Kaggle account
and configure the required authentication credentials.

### 5. Add the trained CNN model

The application loads the trained CNN from:

```text
plant_disease_model_cnn.keras
```

The trained CNN has been integrated and tested locally. Place the
team-provided model at the path above if it is not already present.

The application can still launch without the model, but
disease predictions will not be available.

### 6. Launch Leaf Lens

```bash
python -m streamlit run app.py
```

Open the following address in a web browser:

http://localhost:8501

To stop the application, press Ctrl+C in the terminal.

Activate the virtual environment in every new terminal.
In VS Code, select the .venv kernel for notebooks.

## Using Leaf Lens

1. Launch the application.
2. Upload a clear image of a supported plant leaf.
3. Review the uploaded image preview.
4. Click Analyze Leaf.
5. View the plant type, disease classification, health status
   and model confidence.

Use a clear, well-lit photograph of one leaf on a plain background
where possible. Avoid blurry images, collages and multiple leaves.

Predictions are intended to assist plant disease identification
and should not replace expert assessment.

Model confidence represents the probability assigned by the
model to its predicted class and does not guarantee accuracy.

## Supported classifications

### Bell Pepper

- Bacterial Spot
- Healthy

### Potato

- Early Blight
- Late Blight
- Healthy

### Tomato

- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Two-Spotted Spider Mite
- Target Spot
- Yellow Leaf Curl Virus
- Mosaic Virus
- Healthy

Total: 15 classification categories.

## Data

| Dataset | Source | Use |
|---|---|---|
| PlantVillage | Kaggle: emmarex/plantdisease | Train, validation, lab test |
| PlantDoc | GitHub: pratikkayal/PlantDoc-Dataset | Field test only (never trained on) |

Data preparation is in notebooks/01_explore_data.ipynb:

- PlantVillage: 20,638 images in 15 classes, all readable.
  14 exact duplicate pairs removed by MD5 hash, leaving
  20,624 unique images. The Kaggle archive also contains a
  nested duplicate copy of the dataset, which is excluded.

- Classes are imbalanced: from 152 images (Potato healthy)
  to 3,208 (Tomato yellow leaf curl virus). Splits are
  stratified, and class weights and macro F1 are used to
  account for this.

- Splits: stratified 70 / 15 / 15 (seed 42): 14,436 train,
  3,094 validation and 3,094 test. Saved in splits/.
  Everyone uses these files; do not re-split.

- Field test set: PlantDoc folders mapped to 12 of the 15
  classes, giving 1,089 images after removing duplicates,
  with no overlap with PlantVillage. Potato healthy and
  Tomato target spot have no PlantDoc equivalent, and Tomato
  spider mites has only 2 images, so these three classes
  are evaluated on lab data only.

- macOS/Windows note: PlantDoc contains a few filenames
  that differ only by case. On case-insensitive file systems
  git keeps one of each pair; this affects 1 image in a
  class we use.

## Using the data in code

All loading goes through src/data.py:

```python
import sys
sys.path.append("../src")

from data import (
    load_datasets,
    get_class_weights,
    load_baseline_arrays,
    preprocess_image,
    CLASS_NAMES
)

ds = load_datasets()
weights = get_class_weights()
X, y = load_baseline_arrays("train")
```

- Images are resized to 128 x 128 and scaled to 0-1 by
  preprocess_image.
- The demo application uses the same preprocessing function.
- Label numbers follow the order in splits/labels.json.
- Logistic regression uses flattened 32 x 32 RGB images.

## System architecture

The application consists of three main components:

### User Interface (app.py)

The Streamlit interface handles image uploads, image previews,
model availability, prediction requests, result presentation
and error messages.

### Prediction Module (src/predict.py)

The prediction module connects the user interface to the CNN.

It contains the following functions:

- prepare_image(): Converts uploaded images to RGB, resizes
  and normalizes them, and adds the batch dimension.

- get_label_details(): Converts classification indices into
  readable plant names, disease names and health statuses.

- load_model(): Loads the trained CNN and checks whether the
  model file exists.

- predict_image(): Processes an image, obtains model
  probabilities, identifies the predicted class and returns
  classification details and confidence.

### Trained CNN Model

The CNN is responsible for classifying the preprocessed image
into one of the 15 supported categories.

The current prediction module expects an input shape of
(1, 128, 128, 3) and an output containing 15 class probabilities.

The trained model was successfully loaded locally with input shape
(None, 128, 128, 3) and output shape (None, 15).

## Application workflow

1. User uploads a plant leaf image.
2. The application validates and displays the image.
3. The prediction module converts the image to RGB.
4. The image is resized to 128 x 128 pixels.
5. Pixel values are normalized to the range 0-1.
6. A batch dimension is added.
7. The CNN generates classification probabilities.
8. The highest probability determines the predicted class.
9. The class index is converted into readable information.
10. The application displays the prediction and confidence.

## Automated testing

The prediction module is tested using Python's built-in
unittest library.

Run the tests from the project root:

```bash
python -m unittest discover -s tests -v
```

### Test coverage

| Test category | Tests | Passed |
|---|---:|---:|
| Image preprocessing | 5 | 5 |
| Classification and label mapping | 5 | 5 |
| Missing-model handling | 1 | 1 |
| Mock prediction | 1 | 1 |
| Invalid model outputs | 2 | 2 |
| Total | 14 | 14 |

All 14 automated tests passed again after CNN integration on
December 17, 2026 (0.218 seconds).

The tests verify image dimensions, normalization, data types,
RGB conversion, classification mapping, missing-model handling,
prediction interpretation and invalid model outputs.

Mock predictions are used to verify the prediction module
independently of the trained CNN.

These results represent software testing, not CNN classification
accuracy.

## Manual interface testing

The following application features were verified:

- Successful application launch.
- Image upload and preview.
- Image dimension display.
- Analyze Leaf button.
- Model availability status.
- Missing-model warning.
- Resetting the interface after removing an image.
- Preservation of the application theme and layout.

### Live CNN integration testing

Six labelled single-leaf images supplied by the dataset preparation
team member were uploaded individually through the Streamlit interface.

| Expected classification | Predicted classification | Confidence | Result |
|---|---|---:|---|
| Tomato Healthy | Tomato Healthy | 99.98% | Pass |
| Tomato Bacterial Spot | Tomato Bacterial Spot | 99.99% | Pass |
| Potato Late Blight | Potato Late Blight | 93.10% | Pass |
| Potato Early Blight | Potato Early Blight | 90.76% | Pass |
| Bell Pepper Healthy | Bell Pepper Healthy | 77.72% | Pass |
| Bell Pepper Bacterial Spot | Bell Pepper Bacterial Spot | 99.99% | Pass |

All six predictions matched the supplied labels (6/6), with mean
confidence of 93.59% based on the displayed values. This verifies
end-to-end operation on these selected examples, not overall model
accuracy. Original dataset filenames are needed to independently
confirm membership in the held-out test split.

Screenshots of the live tests are stored in `figures/ui_tests/`.

## Compatibility notes

The application was developed and tested locally using:

- Python 3.12
- TensorFlow 2.16.2 on Intel macOS
- Streamlit 1.45.1
- Setuptools 70.3.0 on Intel macOS

The requirements file includes platform-specific dependencies
to support TensorFlow on Intel Macs.

The prediction module also includes an import compatibility
workaround for TensorFlow on Intel macOS.

## Project structure

```text
plant-leaf-disease-cnn/
    .streamlit/
        config.toml

    figures/
        class_counts.png
        sample_grid.png
        ui_tests/

    models/
        plant_disease_model_cnn.keras

    notebooks/
        01_explore_data.ipynb
        02_test_data.ipynb
        03_logistic_regression.ipynb
        04_cnn.ipynb

    splits/
        train.csv
        val.csv
        test.csv
        field_test.csv
        labels.json

    src/
        data.py
        download_data.py
        predict.py

    tests/
        test_predict.py

    app.py
    requirements.txt
    README.md
    .gitignore
```

The downloaded datasets and virtual environment are not
committed to the repository.

## Results

The following results are recorded in the saved outputs of
`notebooks/03_logistic_regression.ipynb` and `notebooks/04_cnn.ipynb`.
They are separate from the six-image interface demonstration.

| Model | PlantVillage accuracy | PlantVillage macro F1 | PlantDoc accuracy | PlantDoc macro F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 70.69% | 66.65% | 10.01% | 4.98% |
| CNN | 90.95% | 90.23% | 11.48% | approximately 5% |

The CNN improved laboratory test accuracy by 20.26 percentage points
compared with the logistic regression baseline. Both models performed
poorly on the field dataset, indicating limited generalization to
real-world photographs. The CNN field macro F1 is reported at the
precision available in the notebook classification report.

## Limitations

- The model is a single-image classifier, not an object detector or
  segmentation system. It does not identify multiple leaves separately.
- The model selects one of 15 known classes even for unsupported inputs.
- Confidence is not a guarantee of correctness.
- Field images with complex backgrounds, lighting variations and other
  differences from laboratory images remain challenging.
- The application is a prototype and is not a substitute for expert
  plant disease assessment.

## Current development status

- Dataset preparation: Completed.
- Logistic regression baseline: Notebook completed.
- User interface: Completed.
- Prediction module: Implemented and tested.
- Backend and frontend integration: Implemented.
- Automated testing: 14 tests passed.
- CNN training and evaluation: Completed.
- Trained CNN integration: Completed.
- Final end-to-end demonstration testing: 6/6 supplied labels matched.
- Repository synchronization and final submission: Pending.

## Team

| Member | Role |
|---|---|
| Matthew Aberdeen | Dataset preparation and image preprocessing |
| Samuel Cummings | CNN implementation, training and optimization |
| Roshaun Marshall | Logistic regression baseline and model evaluation |
| Rahjay Jones | User interface and system integration |

## Sources

- PlantVillage dataset: Hughes & Salathé (2015), via Kaggle
  (emmarex/plantdisease).

- PlantDoc dataset: Singh et al. (2020), "PlantDoc: A Dataset
  for Visual Plant Disease Detection", via GitHub
  (pratikkayal/PlantDoc-Dataset).
