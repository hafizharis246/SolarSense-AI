# SolarSense AI

SolarSense AI is an image-classification project that identifies the visible condition of a solar panel:

**[View the live Streamlit application](https://tzdmglnruqojwrpgk8wczh.streamlit.app/)**

- **Clean** - the panel does not appear to require cleaning or physical maintenance.
- **Dusty** - dust or surface contamination appears to be present.
- **Visibly_Damaged** - visible physical damage is detectable.

The repository contains a complete PyTorch training notebook, a trained ResNet18 model, evaluation artifacts, sample images, and a Streamlit web application for interactive inference.

![Training and validation curves](results/training_curves.png)

## Project Overview

The project uses transfer learning with a pretrained ResNet18 image classifier. Solar-panel images are resized, normalized, split into training/validation/test sets, and passed through a weighted cross-entropy loss function to account for class imbalance. The best model is selected by the lowest validation loss, evaluated on a held-out test set, and packaged for use by the Streamlit application.

### Key Features

- End-to-end training workflow in `Notebook.ipynb`
- Transfer learning with pretrained ResNet18
- Training augmentations for better visual generalization
- Stratified 70/15/15 train, validation, and test split
- Class-weighted loss for the underrepresented damaged-panel class
- Test metrics, confusion matrix, prediction records, and training history
- Upload-based solar-panel inspection through Streamlit
- Per-class probability display and maintenance suggestions
- Automatic use of CUDA when a compatible GPU is available

## Model Performance

The final model was evaluated on **65 held-out test images**.

| Metric | Score |
|---|---:|
| Test accuracy | 87.69% |
| Macro precision | 86.68% |
| Macro recall | 90.48% |
| Macro F1-score | 88.17% |

### Per-Class Test Results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Clean | 86% | 89% | 88% | 28 |
| Dusty | 92% | 82% | 87% | 28 |
| Visibly_Damaged | 82% | 100% | 90% | 9 |

The confusion matrix for the test set is saved at [results/confusion_matrix.png](results/confusion_matrix.png).

![Test confusion matrix](results/confusion_matrix.png)

> Performance figures describe this specific dataset and train/validation/test split. Results may differ on new environments, panel designs, cameras, lighting conditions, or severe weather contamination.

## Classes and Outputs

| Predicted class | Streamlit recommendation |
|---|---|
| `Clean` | The panel looks clean. Routine monitoring is sufficient. |
| `Dusty` | The panel appears dusty. Schedule cleaning to maintain efficiency. |
| `Visibly_Damaged` | Visible damage is detected. Arrange a professional inspection. |

The model is a visual screening tool, not a substitute for electrical testing or a professional inspection.

## Directory Structure

```text
SolarSenseAI/
|-- Notebook.ipynb                 # Complete training and export notebook
|-- app.py                         # Streamlit inference application
|-- requirements.txt               # Application dependencies
|-- solarsense_ai_model.pth        # Root model package used by app.py
|-- models/
|   |-- solarsense_ai_model.pth    # Notebook-exported model package
|   `-- class_names.json           # Ordered class label file
|-- results/
|   |-- confusion_matrix.png       # Test-set confusion matrix
|   |-- evaluation_metrics.sehrish # Saved test metrics
|   |-- training_curves.png        # Loss and accuracy curves
|   |-- training_history.csv       # Per-epoch training and validation history
|   |-- train.csv                  # Training split metadata
|   |-- validation.csv             # Validation split metadata
|   |-- test.csv                   # Test split metadata
|   `-- test_predictions.csv       # Test image predictions and correctness
`-- sample_images/                 # Example images for manual testing
```

The virtual environment `.venv` is local development infrastructure and should normally be excluded from Git.

## Notebook Workflow

`Notebook.ipynb` is organized into nine stages.

### 1. Environment setup

- Imports NumPy, pandas, Matplotlib, Pillow, scikit-learn, KaggleHub, and PyTorch.
- Sets the random seed to `42` for reproducible Python, NumPy, and PyTorch behavior.
- Selects CUDA if available and otherwise falls back to CPU.
- Downloads the [Solar Panel Images dataset](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images) with KaggleHub.

### 2. Dataset inspection and cleaning

- Searches the downloaded dataset recursively for JPG, JPEG, PNG, BMP, and WebP images.
- Maps the relevant source folders to three labels:
  - `Clean`
  - `Dusty`
  - `Physical-Damage` -> `Visibly_Damaged`
- Verifies that every selected image can be opened and has at least `32 x 32` pixels.
- Calculates SHA-256 hashes, detects conflicting duplicate labels, and removes exact duplicate images.
- The original dataset contained 452 selected valid records; 19 exact duplicates were removed, leaving 433 unique images.

The final class distribution was:

| Class | Images after cleaning |
|---|---:|
| Clean | 186 |
| Dusty | 183 |
| Visibly_Damaged | 64 |

### 3. Stratified data split

The unique dataset was split with `random_state=42`:

- **70% training:** 303 images
- **15% validation:** 65 images
- **15% test:** 65 images

| Split | Clean | Dusty | Visibly_Damaged | Total |
|---|---:|---:|---:|---:|
| Train | 130 | 128 | 45 | 303 |
| Validation | 28 | 27 | 10 | 65 |
| Test | 28 | 28 | 9 | 65 |

The split CSV files preserve each selected image path and label for reproducible analysis.

### 4. Image preprocessing

All images are converted to RGB and resized to `224 x 224`.

Training augmentation includes:

- Random horizontal flip with 50% probability
- Random rotation up to 10 degrees
- 10% brightness jitter
- 10% contrast jitter
- 5% saturation jitter

Training and evaluation images are converted to tensors and normalized using standard ImageNet mean and standard deviation values:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

Validation and test images use deterministic resizing and normalization without augmentation. DataLoaders use a batch size of `32`.

### 5. Model construction and training

- Base architecture: ResNet18
- Initial weights: pretrained on ImageNet
- Final layer: `nn.Linear(512, 3)`
- Optimizer: AdamW
- Learning rate: `0.0001`
- Weight decay: `0.0001`
- Loss: weighted cross-entropy
- Epochs: `10`
- Learning-rate scheduler: ReduceLROnPlateau
- Scheduler factor: `0.5`
- Scheduler patience: `2` epochs

The training class weights were approximately:

| Clean | Dusty | Visibly_Damaged |
|---:|---:|---:|
| 0.7769 | 0.7891 | 2.2444 |

The model state with the lowest validation loss was restored after training. The recorded peak validation accuracy was `92.31%`; the ten-epoch run showed increasing training accuracy with validation loss rising after the earlier epochs, which suggests possible overfitting risk and is an area for further tuning.

### 6. Evaluation

The notebook runs the saved best model on the test loader without gradient calculation and reports:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Per-class precision, recall, F1-score, and support
- Confusion matrix
- Individual test predictions with confidence values

The results are saved to `results/evaluation_metrics.sehrish`, `results/confusion_matrix.png`, `results/training_history.csv`, and `results/test_predictions.csv`.

### 7. Model package export

The exported model package contains:

- `model_name`
- `model_state_dict`
- `class_names`
- `class_to_index`
- `image_size`
- `imagenet_mean`
- `imagenet_std`
- `test_metrics`

It is saved to `models/solarsense_ai_model.pth` and copied as `solarsense_ai_model.pth` in the project root for direct use by `app.py`.

### 8. Single-image and batch inference

The notebook demonstrates prediction on one random test image and every test image. Predictions use the same resize and ImageNet normalization pipeline as validation.

### 9. Packaging

The notebook lists and packages the generated project files and includes cells that create `app.py` and `requirements.txt`.

## Streamlit Application

`app.py` provides the deployment-facing inference interface.

### Application behavior

1. Configures a centered Streamlit page titled "SolarSense AI".
2. Selects CUDA when available and otherwise uses CPU.
3. Loads `solarsense_ai_model.pth` once with `@st.cache_resource`.
4. Rebuilds a ResNet18 architecture and replaces its final fully connected layer.
5. Loads the saved model state and model metadata.
6. Accepts JPG, JPEG, and PNG uploads.
7. Converts the upload to RGB and applies the saved `224 x 224` preprocessing pipeline.
8. Runs the image through the model and applies softmax.
9. Displays the predicted class, confidence, all class probabilities, and a recommended action.

## Installation

### Prerequisites

- Python 3.9 or newer
- PyTorch
- Enough disk space for the model package
- Internet access only for installing packages or retraining from Kaggle

### Recommended setup

On Windows PowerShell:

```powershell
git clone <your-repository-url>
cd SolarSenseAI

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux:

```bash
git clone <your-repository-url>
cd SolarSenseAI

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dependencies listed in `requirements.txt` are:

```text
streamlit
torch
torchvision
pillow
numpy
```

## Running the App

Start Streamlit from the project root:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, commonly:

```text
http://localhost:8501
```

Upload a solar-panel image in JPG, JPEG, or PNG format. The application will return the top predicted class, confidence, and probability for every class.

The app must be launched from the project root unless `MODEL_PATH` is changed, because it loads `solarsense_ai_model.pth` by relative path.

## Rebuilding the Model

Open `Notebook.ipynb` in Jupyter, Google Colab, or VS Code and run the cells in order.

For KaggleHub to download the source dataset, your environment must have:

- Kaggle credentials or a Kaggle-enabled runtime
- Internet access
- The required notebook packages

The notebook uses Kaggle-specific paths for downloading and exporting the project. When rerunning outside Kaggle, update `DATASET_ID`, `DATASET_PATH`, `PROJECT_DIR`, `MODEL_DIR`, `RESULT_DIR`, and `PREDICTION_DIR` to local paths.

After retraining, ensure the generated model is placed at the project root as `solarsense_ai_model.pth` or update `MODEL_PATH` in `app.py`.

## Retraining Recommendations

Potential improvements include:

- Adding more `Visibly_Damaged` samples
- Using stronger augmentation
- Testing additional backbones
- Unfreezing a controlled number of ResNet18 layers
- Trying weighted or focal loss
- Using early stopping
- Performing k-fold cross-validation
- Increasing test-set diversity
- Calibrating confidence scores
- Collecting data under varied weather and camera conditions

## Dataset and Evaluation Files

- `train.csv`, `validation.csv`, and `test.csv` contain the image paths and labels used in each split.
- `training_history.csv` contains per-epoch loss and accuracy values.
- `test_predictions.csv` contains actual classes, predicted classes, confidence scores, image paths, and correctness flags.
- `evaluation_metrics.sehrish` is a JSON file containing aggregate test metrics and class names.
- `training_curves.png` and `confusion_matrix.png` are ready-to-use visualizations for reports or publications.

## Limitations

- Dust, bird droppings, snow, and other contaminants may look visually similar.
- High confidence does not guarantee a correct diagnosis.
- The test set is relatively small and has fewer visibly damaged examples.
- The model should not replace electrical inspection, thermal imaging, structural checks, or maintenance procedures.
- Image quality, angle, resolution, glare, weather, and panel type can affect predictions.

## Security and Data Use

- Do not upload sensitive or private imagery to public deployments.
- If deploying publicly, consider authentication and file-size limits.
- Validate or sanitize operational environments before exposing the app.
- The model package should be loaded with care, as PyTorch serialized files use Python object serialization.
