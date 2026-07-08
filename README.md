# 🎭 Real-Time Face Emotion Detection System

An end-to-end computer vision and deep learning project that detects human facial emotions in real-time using a live webcam feed. This project utilizes a custom **Convolutional Neural Network (CNN)** built with TensorFlow/Keras and leverages **OpenCV** for face detection and preprocessing.

---

## 🚀 Key Features
* **Real-time Detection:** High-frame-rate face tracking and emotion prediction via webcam.
* **Lightweight CNN Architecture:** Optimized deep learning layers ensuring quick inference without high computational overhead.
* **Data Augmentation:** Embedded `ImageDataGenerator` workflows (rotation, zoom, horizontal flips) to minimize overfitting.
* **Multi-class Robustness:** Classifies 7 core human facial expressions: *Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise*.

---

## 📽️ Project Demo

https://github.com/user-attachments/assets/971d56e7-4cf9-4b7e-8804-6eefebe5c7fe


---

## 🛠️ Tech Stack & Dependencies
* **Language:** Python 3.x
* **Deep Learning Framework:** TensorFlow / Keras
* **Computer Vision:** OpenCV (cv2)
* **Scientific Computing:** NumPy

---

## 📁 Project Structure
```text
├── haarcascade_frontalface_default.xml  # OpenCV Pre-trained Face Detection Model
├── model_train.py                       # CNN Training Script (with Data Augmentation)
├── detect_emotion.py                    # Real-time Inference & Webcam Pipeline Script
├── emotion_model.h5                     # Trained Model Weights & Architecture
└── README.md                            # Project Documentation

---

## ⚙️ Installation & Usage Guide

### 1. Clone the Repository
```bash
git clone [https://github.com/SWEETY123kumari/face_emotion_detection.git](https://github.com/SWEETY123kumari/face_emotion_detection.git)
cd face_emotion_detection
```

---

* **Install Required Packages**
Install the required environment dependencies directly via pip:
* pip install tensorflow opencv-python numpy
  
* **Model Training**
If you have the dataset configured under a local folder structured as dataset/train and dataset/test, you can retrain the network using:
                     python model_train.py



https://github.com/user-attachments/assets/c72cf719-4f2d-4a06-8dae-30214be24694

* **Run Live Detection**
To launch your webcam and start detecting emotions instantly, execute:
                     python detect_emotion.py

* **Controls:** Press q while focusing on the video window to safely close the camera stream and terminate the script.

  
