# Brain MRI Tumor Detection

A Deep Learning project to classify Brain MRI scans into 4 categories: **Glioma, Meningioma, No Tumor, and Pituitary**.

The project uses an **EfficientNet-B0** model connected to a **Streamlit** web application.

## 🎥 Demo Video
[Watch the Demo Video](https://drive.google.com/file/d/1VoNtkN3Pd_-t_hbc6urlIUB52jTHn-4h/view?usp=sharing)

## 📂 Project Structure

```
brain_mri_project/
├── dataset/              # Dataset Folder (Do not modify)
│   ├── Training/         # Training Images
│   └── Testing/          # Testing Images
├── model/                # Project Scripts & Model
│   ├── train.py          # Script to train the model
│   ├── predict.py        # Script to predict on a single image
│   ├── app.py            # Streamlit Web Application
│   ├── requirements.txt  # Python Dependencies
├── sample_data/          # Small sample dataset for demo/testing
├── plots/                # Training performance plots
└── README.md             # Project Documentation
```

## 🚀 Setup & Installation

**1. Install Dependencies**
Open a terminal in the main project folder (`brain_mri_project`) and run:
```bash
pip install -r model/requirements.txt
```

## 🧠 Training the Model

To train the EfficientNet-B0 model on your dataset, run:
```bash
python model/train.py
```
- This will load images from `dataset/Training` and `dataset/Testing`.
- It will save the trained model to `model/brain_mri_model.h5`.
- **Note:** Training may take some time depending on your hardware.

## 🔮 Running Predictions (CLI)

To test the model on a single image via command line:
```bash
python model/predict.py
```
*You can modify `model/predict.py` to point to a specific image path if needed.*

## 🌐 Running the Web App

To start the user-friendly Streamlit interface:
```bash
streamlit run model/app.py
```
- A web page will open in your browser.
- Upload an MRI image (JPG/PNG).
- The app will display the tumor type and confidence score.

## 🛠 Tech Stack
- **TensorFlow/Keras**: Deep Learning
- **EfficientNet-B0**: Transfer Learning Model
- **Streamlit**: Web Interface
- **OpenCV / Pillow**: Image Processing
