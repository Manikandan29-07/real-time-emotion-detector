Real-Time Facial Emotion Recognition

This project is a simple, real-time facial emotion recognition system using a webcam. It detects a person's face and classifies their emotion from a live video stream.

Features
-Real-Time Detection: Processes video frames from a webcam to detect faces instantly.

-Emotion Classification: Classifies a detected face into one of seven emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, or Neutral.

-Lightweight: Uses a pre-trained model optimized for quick inference.

How It Works
The system uses a two-step pipeline:

Face Detection: A pre-trained Haar Cascade classifier from OpenCV is used to quickly locate faces in each video frame.

Emotion Classification: The detected face region is then fed into a pre-trained Convolutional Neural Network (CNN) model, built with TensorFlow, which outputs the predicted emotion.

Getting Started
Follow these steps to set up and run the project locally.

Prerequisites
Python 3.x

A webcam

1. Clone the Repository
   Clone this repository to your local machine using the following command:

Bash

git clone <repository-url>
cd <repository-name>

2. Set Up the Environment
   Create a virtual environment and install the required libraries:

Bash

# Create and activate the virtual environment

python -m venv venv

# On Windows

venv\Scripts\activate

# On macOS/Linux

source venv/bin/activate

# Install dependencies from requirements.txt

pip install -r requirements.txt 3. Download External Files
This repository does not include the large model files. You need to download them and place them in your project folder.

Face Detection Model (.xml): Download the haarcascade_frontalface_default.xml file. You can get it directly from the OpenCV GitHub repository here:

"https://github.com/opencv/opencv/tree/master/data/haarcascades"

Emotion Recognition Model (.h5): Download the pre-trained emotion recognition model and place it in the project folder.
Emotion Recognition Model
"https://huggingface.co/Hammad712/Emotion_Detection/blob/main/emotion_detection_model.h5"

Usage
Once you have downloaded all the files and installed the dependencies, run the main script from your terminal:

Bash

python emotion_detector.py
A window will open showing your webcam feed with real-time emotion detection. Press q to exit.
