# Lab 1: Real-Time Rotational Dynamics & Edge-AI Payload Safety System

A TinyML pipeline that watches a phone's gyroscope and predicts, **up to 2 seconds before it happens**, when a payload resting on the phone is about to fall off. The final model is a 545-parameter neural network, quantized to **INT8 (3.52 KB)** and exported as a C header for TensorFlow Lite Micro on Arduino / ESP32-class microcontrollers.

![Raw gyroscope signal](assets/raw_signal.png)

## The experiment

A coin was placed on a smartphone, and the phone was tilted and rotated by hand until the coin slid off. The coin was then put back and the process repeated. The whole session was recorded with the **phyphox** app (*Gyroscope – Rotation Rate*) at roughly 100 Hz:

| Property | Value |
|---|---|
| Samples | 5,334 |
| Duration | 53.5 s |
| Channels | angular velocity x, y, z (rad/s) + magnitude |
| Falls captured | 4 (at 18.0 s, 31.6 s, 43.0 s, 50.7 s) |

The raw recording is in [`data/`](data/).

## Pipeline

```
phyphox CSV ─► clean & trim ─► resample 100 Hz ─► 5 Hz low-pass ─► detect falls & label
      ─► 1 s windows (50% overlap) ─► 24 features ─► standardize ─► tiny MLP
      ─► TFLite (FP32 / dynamic / INT8) ─► model.h ─► on-device SAFE / FALL
```

### 1. Preprocessing
- Drop missing rows and trim the idle start/end (|ω| < 0.3 rad/s).
- Resample to an exact 100 Hz grid so every window has the same length.
- 4th-order Butterworth low-pass at 5 Hz, applied with `filtfilt` (zero phase), removes hand-shake vibration.

![Low-pass filter](assets/lowpass_filter.png)

### 2. Automatic labelling
After each fall the phone stayed still while the coin was replaced. A fall is therefore marked at the start of every quiet period (rolling mean |ω| < 0.3 rad/s) longer than 1.5 s. The **2 seconds before each fall** are labelled `FALL` and everything else `SAFE`.

![Detected falls](assets/fall_detection.png)

### 3. Windowing & features
- 1-second windows (100 samples), 50% overlap → **105 windows** (89 SAFE, 16 FALL).
- For each of x, y, z and the magnitude |ω| = √(x² + y² + z²): mean, std, min, max, RMS, range → **24 features**.

### 4. Leak-free split
Overlapping neighbour windows are almost identical, so a random split would leak test data into training. Windows are grouped into blocks of 4 and split with `StratifiedGroupKFold` into **70 / 15 / 15** (train 73, val 16, test 16), keeping FALL windows in every split. Features are standardized using training statistics only.

### 5. Model
```
Input(24) ─► Dense(16, ReLU) ─► Dense(8, ReLU) ─► Dense(1, sigmoid)      545 parameters
```
Adam + binary cross-entropy, class weights for the rare FALL class, and early stopping on validation loss.

![Training curves](assets/training_curves.png)

### 6. Model selection
The MLP was compared against a Decision Tree baseline on the validation set and outperformed it on every metric, so it was kept as the final architecture.

| Model (validation) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 0.625 | 0.333 | 0.200 | 0.250 |
| **MLP** | **0.688** | **0.500** | **0.200** | **0.286** |

## Results

### Test set (unseen data)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Tiny NN (Keras) | 0.812 | 0.500 | 0.667 | 0.571 |

### Quantization

| TFLite model | Size | Test accuracy | Recall | Latency / inference* |
|---|---|---|---|---|
| FP32 | 4.20 KB | 0.812 | 0.667 | 0.0035 ms |
| Dynamic range (8-bit weights) | 4.20 KB | 0.812 | 0.667 | 0.0035 ms |
| **Full INT8** | **3.52 KB** | **0.812** | **0.667** | **0.0035 ms** |

\*Measured with the TFLite interpreter on the Colab CPU, averaged over 1,000 runs; microcontroller latency will be higher.

Full INT8 quantization shrinks the model by ~16% **with no loss in accuracy or recall**, and runs entirely in integer math, so it was chosen as the deployed model. (Dynamic quantization leaves the size unchanged because TFLite skips layers this small.)

<p align="center">
  <img src="assets/int8_confusion_matrix.png" width="340" alt="INT8 confusion matrix">
</p>

### What the model learned
Permutation importance shows which of the 24 features the network relies on to separate SAFE from FALL:

![Feature importance](assets/feature_importance.png)

![Prediction examples](assets/prediction_examples.png)

## Deployment

The INT8 model is written out as a C byte array (equivalent to `xxd -i model_int8.tflite > model.h`) that can be compiled straight into firmware with TensorFlow Lite Micro. The notebook ends with a simulation of the on-device loop:

```
read x, y, z (1 s window) ─► extract 24 features ─► apply saved scaling ─► INT8 model ─► SAFE / FALL
```

## Running it

1. Open [`2548545_Lab1.ipynb`](2548545_Lab1.ipynb) in [Google Colab](https://colab.research.google.com/).
2. Upload `data/Gyroscope (Rotation Rate) 2026-09-22 08-38-38.csv` to `/content/` (the notebook reads from that path).
3. *Runtime → Run all.*

To run locally instead, install the [root requirements](../requirements.txt) and change the path in the *Data Collection* cell to `data/Gyroscope (Rotation Rate) 2026-09-22 08-38-38.csv`.

The notebook generates these artifacts:

| File | Description |
|---|---|
| `phyphox_gyro_data.csv` | Cleaned raw dataset (time, x, y, z) |
| `features.csv` | 24-feature table with labels |
| `models/model.keras` | Full-precision Keras model |
| `models/model_float32.tflite` | TFLite FP32 |
| `models/model_dynamic.tflite` | TFLite dynamic-range quantized |
| `models/model_int8.tflite` | TFLite full INT8 (**final model**) |
| `models/model.h` | INT8 model as a C array for TFLite Micro |
| `models/scaler.json` | Feature names, means and scales for on-device normalization |
| `models/size_latency_comparison.csv` | Size / accuracy / latency table |

## Limitations & next steps
- **Small dataset.** One 53-second session with 4 falls gives only 16 FALL windows and 3 in the test set, so the metrics have wide uncertainty. More sessions, surfaces and payloads would make them more reliable.
- **Single user and device.** Motion style and phone orientation are fixed; data from other people and devices would test generalization.
- **Gyroscope only.** Adding accelerometer data (the actual tilt angle) would probably improve early warning.
- **Latency measured on a PC.** The next step is flashing `model.h` onto a microcontroller and measuring real inference time and RAM use.
