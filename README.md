# TinyML

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-INT8-orange)
![Edge AI](https://img.shields.io/badge/Edge%20AI-microcontrollers-green)
![Labs](https://img.shields.io/badge/labs-8-informational)

Eight notebooks explore how to recognise motion, speech and people with models small enough for edge devices. Labs 1 and 2 use phone sensors. Lab 4 studies how quantization affects an image classifier. Labs 5–9 cover speech and vision, including two ESP32 demos where a laptop supplies the input and the board makes the decision.

## Lab notebooks

| Lab | Notebook | What you build or measure |
|---|---|---|
| 1 | [Real-Time Rotational Dynamics & Edge-AI Payload Safety System](Lab1-Payload-Safety-System/2548545_Lab1.ipynb) | Use a phone gyroscope to predict a payload fall up to two seconds ahead. The 3.52 KB INT8 model reaches 81.2% test accuracy. [Method, results and figures](Lab1-Payload-Safety-System/README.md) |
| 2 | [Multi-Class Human Activity Recognition](Lab2-Human-Activity-Recognition/Lab2_tm_2548545.ipynb) | Classify idle, walking and sit-ups from one-second accelerometer windows. Compare four TensorFlow Lite variants on accuracy, memory footprint and speed. |
| 4 | [Quantization-Aware Training](Lab4-Quantization-Aware-Training/2548545_Lab4_TM.ipynb) | Train MobileNetV2 on CIFAR-10 and compare post-training quantization with quantization-aware training on accuracy, model size and latency. |
| 5 | [Keyword Spotting](Lab5-Keyword-Spotting/2548545_TinyML_Lab5.ipynb) | Train a depthwise separable CNN to distinguish “stop”, other words and silence. Evaluate on unseen speakers and export the INT8 model for Lab 6. |
| 6 | [Streaming Keyword Spotting](Lab6-Streaming-Keyword-Spotting/2548545_TinyML_Lab6.ipynb) | Run the Lab 5 model on sliding audio windows. Tune the detection threshold and count missed stops and false alarms in continuous speech. |
| 7 | [Visual Wake Words with Transfer Learning](Lab7-Visual-Wake-Words/Lab7_VWW_Transfer_Learning.ipynb) | Fine-tune MobileNetV2 to detect people in COCO images. Compare float and INT8 models, choose a threshold on validation data and try it on phone photos. |
| 8 | [Keyword Spotting on ESP32](Lab8-ESP32-Keyword-Spotting/kws_esp32.ipynb) | Recognise “on” and “off” with an INT8 CNN. The laptop sends microphone features over USB and the ESP32 controls an LED. [Download the deployment package](Lab8-ESP32-Keyword-Spotting/kws_package.zip) |
| 9 | [Visual Wake Words on ESP32](Lab9-ESP32-Visual-Wake-Words/visual_wake_words_esp32.ipynb) | Train a small CNN on COCO images and export an INT8 deployment package. The laptop sends webcam frames over USB and the ESP32 lights an LED when it detects a person. |

The numbering follows the submitted labs. This repository contains Labs 1, 2 and 4–9.

<p align="center">
  <img src="Lab1-Payload-Safety-System/assets/fall_detection.png" alt="Lab 1 gyroscope trace showing detected falls and the two-second warning windows" width="90%">
  <br><em>Lab 1 uses the two seconds before each detected fall to label early-warning examples.</em>
</p>

## Running the labs

Open a notebook from the table in [Google Colab](https://colab.research.google.com/) and follow its setup cells. For a local Jupyter environment, clone the repository, create and activate a Python virtual environment, then run `python -m pip install -r requirements.txt` and `jupyter notebook`. The [shared requirements](requirements.txt) cover the core Python stack. Individual notebooks specify additional packages, uploads and hardware steps.

| Labs | Inputs and run order |
|---|---|
| 1 and 2 | Lab 1 includes its [raw gyroscope recording](Lab1-Payload-Safety-System/data/). For Lab 2, supply three phyphox accelerometer recordings named `idle.csv`, `walking.csv` and `situps.csv`. |
| 4 | Run the environment setup cell before importing TensorFlow. The notebook loads CIFAR-10 and uses the TensorFlow Model Optimization Toolkit for quantization-aware training. |
| 5 and 6 | Run Lab 5 first. Lab 6 uses three files exported by Lab 5, `kws_int8.tflite`, `kws_config.json` and `kws_bench_clips.npz`. The live trials also use phone recordings and a microphone. |
| 7 | The notebook downloads COCO data. Supply five phone photos for the final person-detection test. |
| 8 and 9 | Run the training and export cells in Colab. For the hardware demo, connect the ESP32 to the laptop over USB, flash the Arduino sketch and run the laptop script. Lab 8 includes a ready-made ZIP. Lab 9 generates its ZIP in the notebook. |

## References

- Warden, P. & Situnayake, D. *TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers.* O'Reilly, 2019.
- [phyphox smartphone sensors](https://phyphox.org/)
- [TensorFlow Lite post-training quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
- [Visual Wake Words Dataset](https://arxiv.org/abs/1906.05721)
- [COCO dataset](https://cocodataset.org/#download)
- [tinyML Foundation](https://www.tinyml.org/)

## Author

**Samiksha Batra**, [GitHub @Samikshabatra](https://github.com/Samikshabatra)
