import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Load the pre-trained emotion recognition model (we'll assume you have one)
# Note: You'll need to find or train this model yourself. 
# For now, let's assume you have a file named 'emotion_model.h5'.
# If not, you can find simple models on sites like Kaggle.
model = load_model('emotion_detection_model.h5')

# Define the emotions based on your model's output
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


# Start capturing video from the webcam
cap = cv2.VideoCapture(0)

while True:
    # Read the video frame by frame
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Loop through each detected face
    for (x, y, w, h) in faces:
        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Extract the region of interest (the face)
        roi_gray = gray[y:y+h, x:x+w]

        # Resize the face to match your model's input size (e.g., 48x48)
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        # Only predict if the face is large enough
        if np.sum([roi_gray]) != 0:
            # Preprocess the image for the model
            roi = roi_gray.astype('float') / 255.0
            roi = np.expand_dims(roi, axis=0)
            roi = np.expand_dims(roi, axis=-1)

            # Make a prediction
            prediction = model.predict(roi)[0]
            emotion_label = emotions[np.argmax(prediction)]

            # Display the emotion label on the frame
            cv2.putText(frame, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Display the live video feed
    cv2.imshow('Real-Time Emotion Detector', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up and close everything
cap.release()
cv2.destroyAllWindows()