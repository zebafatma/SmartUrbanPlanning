# 🛰️ Smart Urban Planning using AI

An AI-powered web application that performs **road segmentation on satellite imagery** using a **U-Net deep learning model** and combines the extracted road network with **user-provided traffic density** to generate intelligent urban planning recommendations.

Built with **TensorFlow, OpenCV, Streamlit, and Python**.

---

## 📌 Features

- 🛰️ Road segmentation from satellite images using U-Net
- 🚗 User-adjustable traffic density simulation
- 📊 Road and background coverage analysis
- 🎨 Interactive road overlay visualization
- 📈 Dashboard with KPIs and charts
- 💡 AI-assisted urban planning recommendations
- 📄 Downloadable analysis report
- 🖼️ Download predicted mask and overlay image

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- U-Net
- OpenCV
- NumPy
- Matplotlib
- Streamlit

---

## 📂 Project Structure

```
MAJOR_PROJECT_SATELLITE/
│
├── app.py                     # Streamlit Application
│                
│
├── dataset/                   # Training Dataset
├── model/                     # Model Architecture
├── outputs/
│   ├── overlays/
│   ├── predictions/
│   └── reports/
│
├── training/
│
├── utils/
│   ├── analysis.py
│   ├── preprocessing.py
│   ├── recommendations.py
│   ├── report.py
│   ├── visualization.py
│   └── metrics.py
│
├── best_model.keras
├── predict.py
├── train.py
├── test.py
├── road_model.h5
└── README.md
```

---

## ⚙️ Workflow

```
Satellite Image
        │
        ▼
Preprocessing
        │
        ▼
U-Net Road Segmentation
        │
        ▼
Road Coverage Analysis
        │
        ├───────────────┐
        ▼               │
Traffic Density Slider  │
(User Input)            │
        │               │
        └──────► Recommendation Engine
                       │
                       ▼
          Urban Planning Recommendations
                       │
                       ▼
          Dashboard & Downloadable Report
```

---

## 📊 Dashboard

The Streamlit dashboard provides:

- Road Coverage (%)
- Background Coverage (%)
- Traffic Density (%)
- Interactive Overlay
- Pie Chart
- Analysis Summary
- Urban Planning Recommendations
- Download Options

---

## 💡 Recommendation System

The recommendation engine combines:

- Road coverage extracted from satellite imagery
- User-provided traffic density

Based on these inputs, the application suggests urban planning actions such as:

- Road network expansion
- Traffic congestion management
- Infrastructure maintenance
- Alternate route planning
- Accessibility improvements

---

## 📈 Model

### Architecture

- U-Net Convolutional Neural Network

### Input

- 256 × 256 RGB Satellite Image

### Output

- Binary Road Segmentation Mask

### Loss Function

- Binary Cross Entropy + Dice Loss

### Metrics

- Dice Coefficient
- IoU (Intersection over Union)

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/zebafatma/SmartUrbanPlanning
cd MAJOR_PROJECT_SATELLITE
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```


---

## 📄 Output

The application generates:

### Predicted Road Mask

```
outputs/predictions/predicted_mask.png
```

### Overlay Image

```
outputs/overlays/overlay.png
```

### Analysis Report

```
outputs/reports/analysis_report.txt
```

---

## 📷 Usage

1. Launch the Streamlit application.
2. Upload a satellite image.
3. Adjust:
   - Prediction Threshold
   - Overlay Opacity
   - Road Highlight Color
   - Traffic Density
4. Click through the generated dashboard.
5. Download the results.

---

## 📌 Future Enhancements

- Integration with real-time traffic APIs
- Multi-class land-use segmentation
- Building detection
- Green space analysis
- Population density estimation
- GIS integration
- Smart city planning analytics

---

## 👨‍💻 Author

**Zeba Fatma**

Computer Science & Engineering

---

## 📜 License

This project was developed for academic and educational purposes.