# Factory Defect Suite

AI-powered defect detection platform for industrial quality control.

The project combines:

- FastAPI backend
- Streamlit frontend
- PyTorch deep learning models
- Defect classification
- Defect segmentation
- Multiple industrial datasets support

---

## Features

### Defect Classification

Detect and classify manufacturing defects from uploaded images.

### Defect Segmentation

Generate pixel-level defect masks for surface inspection tasks.

### Multiple Dataset Support

Currently includes:

- NEU Surface Defect Dataset
- Severstal Steel Defect Dataset

---

## Tech Stack

- Python
- FastAPI
- Streamlit
- PyTorch
- OpenCV
- NumPy
- Pandas

---

## Project Structure

```text
factory_defect_suite/
│
├── app/
│   ├── backend/
│   │   ├── api.py
│   │   ├── train.py
│   │   └── ...
│   │
│   └── frontend/
│       └── streamlit_app.py
│
├── models/
│   ├── neu_best.pt
│   ├── severstal_best.pt
│   └── metadata files
│
├── requirements.txt
└── README.md
```
