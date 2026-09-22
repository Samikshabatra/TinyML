# Lab 1: Real-Time Rotational Dynamics & Edge-AI Payload Safety System

> **Predicting a payload fall before it happens, using only a gyroscope and a 3.5 KB neural network.**

![Model size](https://img.shields.io/badge/model-3.52%20KB%20INT8-blue)
![Parameters](https://img.shields.io/badge/parameters-545-informational)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-81.2%25-success)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-Micro%20ready-orange)
![Colab](https://img.shields.io/badge/runs%20on-Google%20Colab-yellow)

A complete TinyML pipeline, from phone sensor recording to a microcontroller-ready C header. It reads the angular velocity of a tilting and rotating device and classifies every 1-second window as **SAFE** or **FALL**. **FALL** means the payload on top is expected to slide off within the next 2 seconds.

![Raw gyroscope signal](assets/raw_signal.png)

---

## Table of contents

1. [Motivation](#1-motivation)
2. [Problem statement](#2-problem-statement)
3. [Experimental setup & data collection](#3-experimental-setup--data-collection)
4. [Dataset](#4-dataset)
5. [Pipeline overview](#5-pipeline-overview)
6. [Preprocessing](#6-preprocessing)
7. [Automatic fall detection & labelling](#7-automatic-fall-detection--labelling)
8. [Windowing](#8-windowing)
9. [Feature engineering](#9-feature-engineering)
10. [Train / validation / test split](#10-train--validation--test-split)
11. [Model architecture & training](#11-model-architecture--training)
12. [Model selection](#12-model-selection)
13. [Evaluation](#13-evaluation)
14. [TFLite conversion & quantization](#14-tflite-conversion--quantization)
15. [Interpretability](#15-interpretability)
16. [Error analysis](#16-error-analysis)
17. [Edge deployment](#17-edge-deployment)
18. [How to run](#18-how-to-run)
19. [Generated artifacts](#19-generated-artifacts)
20. [Hyperparameter reference](#20-hyperparameter-reference)
21. [Limitations & future work](#21-limitations--future-work)
22. [Key takeaways](#22-key-takeaways)
23. [References](#23-references)

---

## 1. Motivation

Drones carrying parcels, delivery robots, warehouse carts, robotic arms and even a waiter's tray face the same problem. If the platform tilts or spins too hard, the payload slides off. By the time an accelerometer registers the drop, the payload has already fallen.

Rotation comes *before* the fall. A gyroscope measures angular velocity directly, so a model that recognises the rotation pattern leading up to a fall can raise an alarm while there is still time to act, for example by levelling the platform, slowing down or warning an operator.

The model has to run **on the device itself**. There is no time for a network round trip, and the hardware is often a microcontroller with a few hundred KB of flash and tens of KB of RAM. That makes this a TinyML problem: the model must be small, fast and integer-only.

## 2. Problem statement

| | |
|---|---|
| **Input** | 1 second (100 samples) of 3-axis gyroscope data: ω<sub>x</sub>, ω<sub>y</sub>, ω<sub>z</sub> in rad/s |
| **Output** | Binary class: `0 = SAFE`, `1 = FALL` (payload expected to fall within ~2 s) |
| **Constraints** | Model < 10 KB, integer-only inference, runs in real time on a microcontroller |
| **Priority metric** | **Recall on FALL.** A missed fall costs more than a false alarm |

## 3. Experimental setup & data collection

| Item | Detail |
|---|---|
| Platform | Smartphone, used as the moving "carrier" |
| Payload | A coin resting on the phone |
| Sensor | Built-in gyroscope (angular velocity, rad/s) |
| App | [phyphox](https://phyphox.org/) → *Gyroscope (Rotation Rate)* experiment |
| Sampling rate | ≈ 100 Hz (Δt ≈ 10 ms) |
| Export | CSV |

**Procedure**

1. Place the coin on the phone and start recording in phyphox.
2. Tilt and rotate the phone by hand, gradually increasing the motion, until the coin slides off.
3. Hold the phone still while the coin is picked up and put back.
4. Repeat. This session captured **four falls**.
5. Stop the recording and export it as CSV.

The still pause after each fall is deliberate. It gives the signal a clear "quiet" marker, so falls can be found automatically instead of hand-labelled (see [§7](#7-automatic-fall-detection--labelling)).

## 4. Dataset

File: [`data/Gyroscope (Rotation Rate) 2026-09-22 08-38-38.csv`](data/)

| Column | Unit | Description |
|---|---|---|
| `Time (s)` | s | Time since recording started |
| `Gyroscope x (rad/s)` | rad/s | Angular velocity around the phone's x-axis |
| `Gyroscope y (rad/s)` | rad/s | Angular velocity around the phone's y-axis |
| `Gyroscope z (rad/s)` | rad/s | Angular velocity around the phone's z-axis |
| `Absolute (rad/s)` | rad/s | √(x² + y² + z²), exported by phyphox (not used; recomputed after filtering) |

| Statistic | Value |
|---|---|
| Samples | 5,334 |
| Duration | 53.51 s |
| Missing values | 0 |
| Falls | 4 (at 18.04 s, 31.60 s, 43.04 s, 50.68 s) |

## 5. Pipeline overview

```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  phyphox CSV │──►│ Clean & trim │──►│ Resample to  │──►│ 5 Hz low-pass│──►│ Detect falls │
│  (x, y, z)   │   │ idle regions │   │ exact 100 Hz │   │ Butterworth  │   │ + label zones│
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └──────┬───────┘
                                                                                   │
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────▼───────┐
│  model.h for │◄──│ INT8 TFLite  │◄──│ Tiny MLP     │◄──│ Standardize  │◄──│ 1 s windows, │
│  TFLite Micro│   │ quantization │   │ 24→16→8→1    │   │ + group split│   │ 24 features  │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
```

## 6. Preprocessing

### 6.1 Clean
The raw CSV is reduced to `time, x, y, z` and saved as `phyphox_gyro_data.csv`. Rows with missing values are dropped (none in this recording).

### 6.2 Trim idle start and end
Samples are kept only between the first and last moment where |ω| > 0.3 rad/s. This removes the time spent pressing *Record* and *Stop*, which is not part of the experiment. Kept range: **0.01 s → 53.10 s**.

### 6.3 Resample to exactly 100 Hz
Phone sensors do not sample at perfectly even intervals. Each axis is linearly interpolated (`np.interp`) onto a uniform 10 ms grid, giving **5,310 samples**. With uniform spacing, every window has exactly the same number of samples and the filter behaves as designed.

### 6.4 Low-pass filter
```python
b, a = butter(4, 5 / (FS / 2), btype="low")   # 4th-order Butterworth, 5 Hz cut-off
filtered[c] = filtfilt(b, a, resampled[c])    # forward-backward = zero phase shift
```
Deliberate tilting happens below a few Hz. Hand tremor and sensor noise sit above that. `filtfilt` runs the filter in both directions, so the smoothed signal is **not delayed** relative to the raw one. That matters because the labels depend on precise fall times.

![Low-pass filter](assets/lowpass_filter.png)

## 7. Automatic fall detection & labelling

Labelling by hand would be slow and inconsistent, so the recording protocol does the work:

```python
mag   = sqrt(x² + y² + z²)                             # filtered magnitude
quiet = rolling_mean(mag, 50 samples) < 0.3 rad/s      # phone is still
fall  = start of any quiet run lasting ≥ 1.5 s         # coin being replaced
```

This gives **4 fall times: 18.04 s, 31.60 s, 43.04 s and 50.68 s**.

**Label definition.** A window is labelled `FALL (1)` if its **end time** lies in `[fall − 2.0 s, fall + 0.25 s]`, and `SAFE (0)` otherwise. The model is therefore trained to recognise the **2 seconds of motion that lead up to a fall**. It is an early-warning model, not a detector of falls that have already happened.

![Detected falls and FALL zones](assets/fall_detection.png)

*Red dashed lines mark detected falls. Shaded red regions are the 2-second FALL zones.*

## 8. Windowing

| Parameter | Value |
|---|---|
| Window length | 100 samples = **1.0 s** |
| Step | 50 samples = 0.5 s (**50% overlap**) |
| Window shape | (100, 3) |
| Total windows | **105** |
| SAFE / FALL | **89 / 16** (≈ 5.6 : 1 imbalance) |

A 1-second window is long enough to capture a full tilting gesture and short enough for a fresh prediction every 0.5 s.

## 9. Feature engineering

Raw windows (300 values) are compressed into **24 hand-crafted features**. That keeps the model tiny, and the same calculations are cheap to run on a microcontroller.

For each of four signals (**x**, **y**, **z** and the magnitude **|ω| = √(x² + y² + z²)**), six statistics are computed:

| Feature | Formula | What it captures |
|---|---|---|
| `mean` | (1/N) Σ s | Steady rotation in one direction (sustained tilt) |
| `std` | √((1/N) Σ (s − μ)²) | How much the motion varies |
| `min` | min(s) | Strongest rotation in the negative direction |
| `max` | max(s) | Strongest rotation in the positive direction |
| `rms` | √((1/N) Σ s²) | Overall rotational energy |
| `range` | max − min | Peak-to-peak swing |

4 signals × 6 statistics = **24 features**, saved as `features.csv` with the label column.

## 10. Train / validation / test split

**The trap.** With 50% overlap, window *i* and window *i+1* share half of their samples. A random split would put near-copies of test windows into training, and the test score would look better than it really is.

**The fix.** Consecutive windows are grouped into **blocks of 4** (`groups = index // 4`), and `StratifiedGroupKFold(n_splits=7)` assigns whole blocks to one split only. Seeds are tried from 42 upward until both validation and test contain at least 2 FALL windows.

| Split | Windows | FALL windows |
|---|---|---|
| Train | 73 (≈ 70%) | 8 |
| Validation | 16 (≈ 15%) | 5 |
| Test | 16 (≈ 15%) | 3 |

**Normalisation.** A `StandardScaler` is fitted **on the training set only** and applied to all three splits, so no information from validation or test leaks in. Its means and scales are exported to `scaler.json` so the device can apply exactly the same transform.

## 11. Model architecture & training

```
Input (24 features)
   │
Dense(16, ReLU)      24×16 + 16 = 400 params
   │
Dense(8, ReLU)       16×8  + 8  = 136 params
   │
Dense(1, sigmoid)     8×1  + 1  =   9 params
   │
P(FALL) ∈ [0, 1]   ──► FALL if ≥ 0.5
                         ─────────────
                         Total: 545 params (2.13 KB in FP32)
```

| Training setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.001 |
| Loss | Binary cross-entropy |
| Batch size | 16 |
| Max epochs | 200 |
| Early stopping | monitor `val_loss`, patience 20, starts at epoch 20, restores best weights |
| Class weights | `balanced` → SAFE 0.56, **FALL 4.56** |
| Random seed | 42 (NumPy, Python and TensorFlow) |
| Epochs actually run | 41 |

The class weights make each missed FALL window cost about 8× more than a misclassified SAFE window. Without them, the model could reach ≈ 85% accuracy by predicting SAFE every time.

![Training curves](assets/training_curves.png)

## 12. Model selection

The MLP was compared with a **Decision Tree** baseline (`max_depth=4`, balanced class weights) on the validation set:

| Model (validation) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 0.625 | 0.333 | 0.200 | 0.250 |
| **Tiny MLP** | **0.688** | **0.500** | 0.200 | **0.286** |

![Decision Tree vs MLP](assets/model_comparison.png)

The MLP is equal or better on every metric. It also maps directly to TFLite Micro kernels (`FULLY_CONNECTED`), so it was chosen.

## 13. Evaluation

Results on the **held-out test set** (16 windows the model never saw during training or selection):

| Metric | Value |
|---|---|
| Accuracy | **0.812** |
| Precision (FALL) | 0.500 |
| Recall (FALL) | **0.667** |
| F1 (FALL) | 0.571 |

<p align="center">
  <img src="assets/confusion_matrix.png" width="340" alt="Keras confusion matrix">
</p>

| | Predicted SAFE | Predicted FALL |
|---|---|---|
| **Actual SAFE** | 11 ✅ | 2 ⚠️ false alarms |
| **Actual FALL** | 1 ❌ missed fall | 2 ✅ |

The model catches 2 of 3 upcoming falls and raises 2 false alarms out of 13 safe windows.

## 14. TFLite conversion & quantization

Three TensorFlow Lite variants were produced from the trained Keras model:

| Variant | How | Weights | Activations / IO |
|---|---|---|---|
| **FP32** | `TFLiteConverter.from_keras_model` | float32 | float32 |
| **Dynamic range** | `optimizations = [Optimize.DEFAULT]` | int8 | float32 |
| **Full INT8** | + representative dataset, `TFLITE_BUILTINS_INT8`, int8 input/output | int8 | **int8** |

For full INT8, the representative dataset (all training windows) lets the converter calibrate the value range of every tensor. Input and output are also int8, so the microcontroller never has to do floating-point maths.

| Model | Size | Test accuracy | Recall | Latency / inference* |
|---|---|---|---|---|
| Keras `.keras` | 31.33 KB | 0.812 | 0.667 | – |
| TFLite FP32 | 4.20 KB | 0.812 | 0.667 | 0.0035 ms |
| TFLite Dynamic | 4.20 KB | 0.812 | 0.667 | 0.0035 ms |
| **TFLite INT8** | **3.52 KB** | **0.812** | **0.667** | **0.0035 ms** |

\*TFLite interpreter on the Colab CPU, averaged over 1,000 invocations. Microcontroller latency will be higher, but still far below the 500 ms between predictions.

**Observations**
- Converting to TFLite alone cuts the file from 31 KB to 4.2 KB by dropping Keras training metadata.
- Dynamic quantization **does not shrink** this model. TFLite skips weight quantization for tensors this small, so the file stays at FP32 size.
- **Full INT8 is 16% smaller than FP32 with no loss** in accuracy or recall, and it runs integer-only. It is the **final deployed model**.

<p align="center">
  <img src="assets/int8_confusion_matrix.png" width="340" alt="INT8 confusion matrix">
</p>

The INT8 confusion matrix is identical to the Keras one (11 / 2 / 1 / 2), which confirms quantization did not change a single prediction on the test set.

## 15. Interpretability

**Permutation importance.** Each feature is shuffled 10 times across the validation and test windows, and the average increase in log-loss is recorded. A bigger increase means the model relies on that feature more.

![Feature importance](assets/feature_importance.png)

- **z-axis rotation dominates.** `z_rms` (0.111), `z_std` (0.087) and `z_max` (0.044) are the three most important features. Energetic, variable rotation around the z-axis is the strongest sign of an upcoming fall in this recording.
- **x-axis and magnitude features help a little** (`x_std`, `mag_rms`, `x_range`, `mag_max`, each ≈ 0.02).
- **y-axis features carry almost no signal.** The motion that caused falls here did not depend much on y rotation.
- **Negative importances** (`z_min` −0.102, `z_range` −0.032, `y_mean` −0.023) mean the loss *improved* when these features were shuffled. The model is probably fitting noise in them, which is a sign of overfitting on a small dataset. These are the first candidates to drop in a smaller model.

**Example windows for each outcome**

![Prediction examples](assets/prediction_examples.png)

## 16. Error analysis

The simulated on-device run over the test windows shows *where* the model goes wrong:

```
Time  39.00 s | Predicted: SAFE | Actual: SAFE
Time  39.50 s | Predicted: SAFE | Actual: SAFE
Time  40.00 s | Predicted: SAFE | Actual: SAFE
Time  40.50 s | Predicted: FALL | Actual: SAFE   ← false alarm
Time  41.00 s | Predicted: FALL | Actual: SAFE   ← false alarm
Time  41.50 s | Predicted: FALL | Actual: FALL
Time  42.00 s | Predicted: SAFE | Actual: FALL   ← missed
Time  42.50 s | Predicted: FALL | Actual: FALL
```

- **Both false alarms happen at 40.5–41.0 s, just before the FALL zone of the 43.04 s fall** (which starts at 41.04 s). The model fired about 0.5 s *earlier* than the 2-second label boundary. In a safety system that is an early warning, not a random false positive. The label boundary is arbitrary, and the physical danger was already building.
- **The one miss (42.0 s) sits between two correct FALL predictions.** In practice, a simple smoothing rule would cover it, for example raising the alarm if any of the last 2–3 predictions is FALL.
- The test windows far from any fall (1.0–2.5 s, 21.0–22.5 s) are all correctly SAFE. No false alarms happen during ordinary motion away from a fall.

## 17. Edge deployment

### 17.1 Model as a C array
The INT8 model bytes are written into `models/model.h`, which is equivalent to `xxd -i model_int8.tflite > model.h`:

```c
unsigned char model_int8_tflite[] = {
  0x20, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, ...   // "TFL3" flatbuffer
};
unsigned int model_int8_tflite_len = 3608;
```

### 17.2 On-device inference loop
The notebook's final cell simulates exactly what the microcontroller does every 0.5 s:

```
┌─────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌────────────┐
│ Read 100 gyro   │─►│ Extract 24       │─►│ Standardize with │─►│ Quantize → int8, │─►│ ≥ 0.5 ?    │
│ samples (x,y,z) │  │ features         │  │ scaler.json      │  │ invoke, dequant  │  │ FALL: SAFE │
└─────────────────┘  └──────────────────┘  └──────────────────┘  └──────────────────┘  └────────────┘
```

```python
def device_predict(xyz_window):
    f = extract_features(xyz_window)                     # 24 floats
    f = (f - scaler.mean_) / scaler.scale_               # same scaling as training
    q = clip(round(f / in_scale + in_zero), -128, 127)   # float → int8
    interpreter.set_tensor(inp, q); interpreter.invoke()
    p = (out_int8 - out_zero) * out_scale                # int8 → probability
    return "FALL" if p >= 0.5 else "SAFE"
```

### 17.3 Porting to a microcontroller
To run this on real hardware, such as an Arduino Nano 33 BLE Sense or an ESP32 with an MPU-6050 or similar IMU:

1. Add `model.h` and the TensorFlow Lite Micro library to the firmware project.
2. Hard-code the 24 `mean` / `scale` values from `scaler.json`.
3. Sample the gyroscope at 100 Hz into a 100-sample ring buffer.
4. Every 50 new samples, compute the 24 features, standardize, quantize, invoke and act on the result.
5. The model needs only `FULLY_CONNECTED` and activation ops, so a `MicroMutableOpResolver` with a handful of ops and a tensor arena of a few KB will be enough.

**Memory budget (approx.):** model 3.5 KB in flash, 100 × 3 float ring buffer ≈ 1.2 KB, and a few KB of tensor arena. This fits easily on the smallest Cortex-M0+ class parts.

## 18. How to run

### Option A: Google Colab (recommended)
1. Open [`2548545_Lab1.ipynb`](2548545_Lab1.ipynb) in [Google Colab](https://colab.research.google.com/) (*File → Upload notebook*).
2. In the Files sidebar, upload `data/Gyroscope (Rotation Rate) 2026-09-22 08-38-38.csv` to `/content/`.
3. *Runtime → Run all*. The whole run takes under a minute on the free CPU runtime.

### Option B: Local Jupyter
```bash
git clone https://github.com/Samikshabatra/TinyML.git
cd TinyML
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Lab1-Payload-Safety-System
jupyter notebook 2548545_Lab1.ipynb
```
Then, in the **Data Collection** cell, change the path:
```python
data = pd.read_csv("data/Gyroscope (Rotation Rate) 2026-09-22 08-38-38.csv")
```

### Using your own recording
Record *Gyroscope (Rotation Rate)* in phyphox using the same protocol (coin on phone, tilt until it falls, **stay still ≥ 1.5 s** while replacing it). Export as CSV and point the Data Collection cell at your file. The fall detection and labelling adapt automatically.

## 19. Generated artifacts

Running the notebook creates:

| File | Description | Used for |
|---|---|---|
| `phyphox_gyro_data.csv` | Cleaned dataset (time, x, y, z) | Raw data deliverable |
| `features.csv` | 105 × 24 feature table + label | Inspection / other models |
| `models/model.keras` | Full-precision Keras model (31.33 KB) | Retraining, backup |
| `models/model_float32.tflite` | TFLite FP32 (4.20 KB) | Reference |
| `models/model_dynamic.tflite` | TFLite dynamic-range (4.20 KB) | Comparison |
| `models/model_int8.tflite` | **TFLite full INT8 (3.52 KB)** | **Deployment** |
| `models/model.h` | INT8 model as a C byte array | Microcontroller firmware |
| `models/scaler.json` | Feature names, means, scales | On-device normalization |
| `models/size_latency_comparison.csv` | Size / accuracy / recall / latency | Lab report |

These are git-ignored because the notebook regenerates them.

## 20. Hyperparameter reference

| Stage | Parameter | Value |
|---|---|---|
| Trim | Activity threshold | 0.3 rad/s |
| Resample | Rate | 100 Hz |
| Filter | Type / order / cut-off | Butterworth / 4 / 5 Hz, zero-phase |
| Fall detection | Rolling window | 50 samples (0.5 s) |
| Fall detection | Quiet threshold | 0.3 rad/s |
| Fall detection | Minimum quiet duration | 1.5 s |
| Labelling | FALL zone | [fall − 2.0 s, fall + 0.25 s] |
| Windowing | Length / step | 100 / 50 samples |
| Split | Group size / folds | 4 windows / 7 folds |
| Model | Layers | 24 → 16 → 8 → 1 |
| Training | LR / batch / max epochs | 0.001 / 16 / 200 |
| Training | Early-stop patience | 20 epochs |
| Baseline | Decision Tree depth | 4 |
| Inference | Decision threshold | 0.5 |

## 21. Limitations & future work

| Limitation | Impact | Next step |
|---|---|---|
| One 53 s session, 4 falls | Only 3 FALL windows in test, so metrics have wide error bars | Record 20+ sessions and report cross-validated mean ± std |
| One person, one phone, one payload | Unknown generalisation | Vary users, devices, payload mass and surface friction |
| Gyroscope only | Rotation *rate* but not the actual tilt *angle* | Fuse the accelerometer, or integrate angle with a complementary filter |
| Fixed 0.5 threshold | Precision/recall trade-off not tuned | Pick the threshold from the validation PR curve to favour recall |
| Independent window predictions | Isolated misses such as 42.0 s | Add temporal smoothing (k-of-n voting) |
| Some features add noise | Negative permutation importance | Feature selection → smaller input, even smaller model |
| Latency measured on a PC | Real MCU timing unknown | Flash to Arduino / ESP32 and measure latency, RAM and power |

## 22. Key takeaways

- **Rotation predicts falls.** Gyroscope energy along a single axis (z) is enough to spot a fall building up ahead of time.
- **A well-designed recording protocol replaces manual labelling.** A still pause after each fall makes labels automatic and reproducible.
- **Overlapping windows need group-aware splits.** Without them, test scores are inflated.
- **Tiny is enough.** 545 parameters and 3.52 KB after INT8 quantization, with no loss of accuracy compared with the float model.
- **"False alarms" need context.** Both came just before a real fall, which is useful behaviour in a safety system.

## 23. References

- [phyphox: physical phone experiments](https://phyphox.org/), RWTH Aachen University
- [TensorFlow Lite post-training quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
- [LiteRT (successor to the TFLite interpreter)](https://ai.google.dev/edge/litert)
- Warden, P. & Situnayake, D. *TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers.* O'Reilly, 2019.
- [scikit-learn `StratifiedGroupKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
- [SciPy `signal.butter` / `signal.filtfilt`](https://docs.scipy.org/doc/scipy/reference/signal.html)

---

<p align="center"><a href="../">← Back to TinyML labs</a></p>
