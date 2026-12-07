# AI Based Skin Disease Classification System

A deep learning project that classifies skin lesion images into seven diagnostic categories using **MobileNetV2** (transfer learning) and serves predictions through a simple **Flask web application**. Users upload a skin image in the browser and get the predicted disease class.

> **Disclaimer:** This project is for educational and research purposes only. It is not a medical device and must not be used as a substitute for professional medical diagnosis.

---

## Features

- Image classification of skin lesions into 7 classes
- Transfer learning with MobileNetV2 (TensorFlow / Keras)
- Lesion-aware train/test split to avoid data leakage
- Flask website for uploading an image and viewing the prediction

## Dataset

This project uses the **HAM10000** ("Human Against Machine with 10000 training images") dataset.

- 10,015 dermatoscopic images with a metadata CSV
- 7 classes:

| Code | Disease |
|------|---------|
| akiec | Actinic keratoses and intraepithelial carcinoma |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

- Split: 80% train / 20% test, grouped by `lesion_id` (7,991 training / 2,024 test images) so images of the same lesion never appear in both sets.

The dataset is not included in this repository because of its size. Download it from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) and place it in a `dataset/` folder.

## Tech Stack

- Python 3
- TensorFlow / Keras (MobileNetV2)
- Pandas, NumPy, Pillow
- Flask (web interface)
- HTML / CSS

## Project Structure

> Adjust file names below to match your actual files.

```
skin-disease-classification/
├── dataset/                # HAM10000 images + metadata CSV (not uploaded)
├── static/                 # CSS and uploaded images
├── templates/              # HTML templates (index, result)
├── train_test_split.py     # lesion_id based 80/20 split
├── train_model.py          # trains MobileNetV2 and saves the model
├── app.py                  # Flask web application
├── model/                  # saved model file (.h5 / .keras)
├── requirements.txt
└── README.md
```

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/skin-disease-classification.git
   cd skin-disease-classification
   ```

2. **(Optional) Create a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Linux / macOS
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Or install them manually:
   ```bash
   pip install tensorflow pandas pillow flask numpy
   ```

4. **Download the HAM10000 dataset** and place it in the `dataset/` folder.

## Usage

### 1. Split the data
```bash
python train_test_split.py
```

### 2. Train the model
```bash
python train_model.py
```
The trained model is saved in the `model/` folder.

### 3. Run the web application
```bash
python app.py
```
Open your browser and go to `http://127.0.0.1:5000`, upload a skin image, and view the predicted class.

## Model and Results

| Item | Details |
|------|---------|
| Base model | MobileNetV2 (pre-trained on ImageNet) |
| Epochs | 5 |
| Test accuracy | ~64% |

Accuracy is limited by the short training time and the strong class imbalance in HAM10000 (the `nv` class dominates).

## Future Improvements

- Train for more epochs and fine-tune deeper MobileNetV2 layers
- Handle class imbalance (class weights, oversampling, augmentation)
- Add confidence scores and per-class probabilities in the web interface
- Evaluate with a confusion matrix, precision, recall and F1-score
- Try other architectures (EfficientNet, ResNet, DenseNet)
- Deploy the web app online

## Author

**Shaik Vasim Taj**
Narayana Engineering College, Nellore, India

## Acknowledgements

- Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
- TensorFlow and Keras documentation

## License

This project is licensed under the MIT License. Add a `LICENSE` file to the repository if you choose this license.
