# TinyML

A collection of TinyML implementations and experiments: machine learning models small enough to run on microcontrollers and other edge devices. Each lab covers the full pipeline, from collecting real sensor data through preprocessing, training, quantization with TensorFlow Lite, and export for embedded deployment.

## Labs

| # | Lab | Sensor | Task | Final model |
|---|---|---|---|---|
| 1 | [Real-Time Rotational Dynamics & Edge-AI Payload Safety System](Lab1-Payload-Safety-System/) | Phone gyroscope (phyphox) | Predict a payload falling off a tilting device up to 2 s ahead | INT8 MLP, **3.52 KB**, 81% test accuracy |

## Pipeline used in each lab

```
Sensor data ─► Preprocessing ─► Feature extraction ─► Tiny model ─► TFLite + INT8 quantization ─► C header (TFLite Micro)
```

## Tech stack

- **Data collection:** [phyphox](https://phyphox.org/) smartphone sensors
- **Signal processing:** NumPy, pandas, SciPy
- **Modelling:** scikit-learn, TensorFlow / Keras
- **Edge deployment:** TensorFlow Lite (FP32, dynamic range, full INT8), TensorFlow Lite Micro C arrays
- **Visualization:** Matplotlib, Seaborn

## Getting started

The notebooks are written for **Google Colab**: open one, upload the CSV from that lab's `data/` folder, and run all cells.

To run locally:

```bash
git clone https://github.com/Samikshabatra/TinyML.git
cd TinyML
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Each lab's README explains its data path and the files it generates.

## Repository structure

```
TinyML/
├── README.md
├── requirements.txt
└── Lab1-Payload-Safety-System/
    ├── README.md                 # method, results, deployment notes
    ├── 2548545_Lab1.ipynb        # end-to-end notebook
    ├── data/                     # raw phyphox gyroscope recording
    └── assets/                   # figures used in the README
```

## Author

**Samiksha Batra**, [GitHub](https://github.com/Samikshabatra)
