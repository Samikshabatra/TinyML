# TinyML

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-INT8-orange)
![Edge AI](https://img.shields.io/badge/Edge%20AI-microcontrollers-green)
![Labs](https://img.shields.io/badge/labs-8-informational)

A collection of **TinyML** implementations and experiments: machine learning models small enough to run on microcontrollers and other edge devices with only kilobytes of memory and milliwatts of power.

Every lab follows the complete path a real embedded ML product takes. It starts with **collecting real sensor data**, then goes through signal processing, feature engineering, training a tiny model, **quantizing it to INT8 with TensorFlow Lite**, and exporting a **C header ready for TensorFlow Lite Micro**.

---

## Labs

| # | Lab | Sensor | Task | Final model | Highlights |
|---|---|---|---|---|---|
| 1 | [**Real-Time Rotational Dynamics & Edge-AI Payload Safety System**](Lab1-Payload-Safety-System/) | Phone gyroscope (phyphox, 100 Hz) | Predict that a payload will fall off a tilting device **up to 2 s before it happens** | 545-param MLP, **INT8, 3.52 KB** | 81.2% test accuracy, no accuracy loss after quantization, automatic labelling, leak-free group split, `model.h` export |
| 2 | [**Multi-Class Human Activity Recognition**](Lab2-Human-Activity-Recognition/Lab2_tm_2548545.ipynb) | Phone accelerometer (phyphox) | Classify idle, walking and sit-ups | Three-class activity classifier | Compares four TensorFlow Lite model variants |
| 4 | [**Quantization-Aware Training**](Lab4-Quantization-Aware-Training/2548545_Lab4_TM.ipynb) | CIFAR-10 images | Classify images into ten categories | MobileNetV2 | Compares quantization-aware training with post-training quantization |
| 5 | [**Keyword Spotting**](Lab5-Keyword-Spotting/2548545_TinyML_Lab5.ipynb) | Mini Speech Commands audio (16 kHz) | Distinguish the spoken word "stop" from other words and silence | INT8 depthwise separable CNN | Uses MFCC features and evaluates on speakers held out from training |
| 6 | [**Streaming Keyword Spotting**](Lab6-Streaming-Keyword-Spotting/2548545_TinyML_Lab6.ipynb) | Recorded and live microphone audio (16 kHz) | Detect the spoken word "stop" in a continuous stream | INT8 keyword classifier from Lab 5 | Evaluates detection thresholds, missed stops, false alarms and inference time |
| 7 | [**Visual Wake Words with Transfer Learning**](Lab7-Visual-Wake-Words/Lab7_VWW_Transfer_Learning.ipynb) | COCO 2017 images | Detect whether a person is present | Fine-tuned MobileNetV2 | Compares float and INT8 models and tunes the detection threshold |
| 8 | [**Keyword Spotting on ESP32**](Lab8-ESP32-Keyword-Spotting/kws_esp32.ipynb) | Google Speech Commands audio | Recognize the spoken commands **on** and **off** | INT8 convolutional neural network | [Deployment package](Lab8-ESP32-Keyword-Spotting/kws_package.zip) includes the ESP32 sketch, model header and laptop script |
| 9 | [**Visual Wake Words on ESP32**](Lab9-ESP32-Visual-Wake-Words/visual_wake_words_esp32.ipynb) | Images | Detect whether a person is present | INT8 convolutional neural network | Trains a small CNN and exports the model for ESP32 inference |

<p align="center">
  <img src="Lab1-Payload-Safety-System/assets/fall_detection.png" alt="Lab 1: detected falls and early-warning zones" width="90%">
  <br><em>Lab 1: gyroscope magnitude with detected falls (red lines) and the 2-second early-warning zones the model learns to recognise.</em>
</p>

---

## What is TinyML?

TinyML runs machine learning inference **directly on low-power microcontrollers** such as Arm Cortex-M boards, ESP32 and Arduino Nano 33 BLE Sense, instead of sending data to the cloud.

| Why on-device? | |
|---|---|
| **Latency** | Decisions in milliseconds, with no network round trip |
| **Privacy** | Raw sensor data never leaves the device |
| **Power** | Runs for months on a coin cell |
| **Offline** | Works without connectivity |
| **Cost** | Microcontrollers cost only a few dollars |

The catch is hardware with **~256 KB of flash and ~64 KB of RAM**. Models have to be tiny, and they usually run on integer-only arithmetic, which is what these labs focus on.

## Common pipeline

```
┌────────────┐   ┌──────────────┐   ┌────────────┐   ┌────────────┐   ┌──────────────┐   ┌─────────────┐
│ Sensor data│──►│ Preprocessing│──►│ Features / │──►│ Tiny model │──►│ TFLite + INT8│──►│ C header    │
│ collection │   │ filter, trim │   │ windowing  │   │ training   │   │ quantization │   │ TFLite Micro│
└────────────┘   └──────────────┘   └────────────┘   └────────────┘   └──────────────┘   └─────────────┘
```

Every lab also covers:
- **Leak-free evaluation**: splits that respect time and window overlap.
- **Baseline comparison**: a classical ML model against the neural network.
- **Quantization study**: FP32, dynamic-range and full INT8 compared on size, accuracy and latency.
- **Interpretability**: permutation feature importance and error analysis.
- **Deployment simulation**: the on-device inference loop reproduced in Python.

## Tech stack

| Area | Tools |
|---|---|
| Data collection | [phyphox](https://phyphox.org/) smartphone sensors |
| Signal processing | NumPy, pandas, SciPy (Butterworth filters, resampling) |
| Classical ML | scikit-learn |
| Deep learning | TensorFlow / Keras |
| Edge optimization | TensorFlow Lite converter: FP32, dynamic range, full INT8 |
| Deployment | TensorFlow Lite Micro C arrays (`xxd -i` equivalent) |
| Visualization | Matplotlib, Seaborn |
| Environment | Google Colab / Jupyter |

## Getting started

### Run in Google Colab (easiest)
1. Open a lab's `.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Upload the CSV from that lab's `data/` folder to `/content/`.
3. *Runtime → Run all*.

### Run locally
```bash
git clone https://github.com/Samikshabatra/TinyML.git
cd TinyML
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Each lab's README says which data path to change for local runs and lists every file the notebook produces.

## Repository structure

```
TinyML/
├── README.md                        # you are here
├── requirements.txt                 # shared Python dependencies
├── .gitignore                       # ignores generated models / CSVs
└── Lab1-Payload-Safety-System/
    ├── README.md                    # full write-up: method, results, deployment
    ├── 2548545_Lab1.ipynb           # end-to-end notebook
    ├── data/                        # raw phyphox gyroscope recording
    └── assets/                      # figures used in the README
```

Model files (`.keras`, `.tflite`, `model.h`, `scaler.json`) are **generated by the notebooks** and git-ignored, so the repository stays small and always matches the code.

## Roadmap

Planned topics for upcoming labs:

- [x] Sensor-based classification with INT8 deployment (Lab 1)
- [ ] Keyword spotting (audio + MFCC features)
- [ ] Visual TinyML (person / object detection on low-resolution images)
- [ ] Anomaly detection with autoencoders on vibration data
- [ ] Deploying to physical hardware (Arduino / ESP32) with on-board latency and power measurements

## References

- Warden, P. & Situnayake, D. *TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers.* O'Reilly, 2019.
- [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
- [TensorFlow Lite post-training quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [tinyML Foundation](https://www.tinyml.org/)
- [phyphox](https://phyphox.org/)

## Author

**Samiksha Batra**, [GitHub @Samikshabatra](https://github.com/Samikshabatra)

If you find this useful, consider giving the repo a ⭐.
