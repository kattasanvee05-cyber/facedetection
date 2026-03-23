import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logs

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque, Counter

# -------------------------------
# Load trained model
# -------------------------------
model = load_model("model.h5")

# -------------------------------
# Class labels - must match training folders
# -------------------------------
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# -------------------------------
# Load OpenCV face detector
# -------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------------------------------
# Start webcam
# -------------------------------
cap = cv2.VideoCapture(0)
print("Press 'Q' to quit...")

# For stable predictions
recent_predictions = deque(maxlen=10)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            # Preprocess face
            face_resized = cv2.resize(face, (48, 48))
            face_resized = face_resized / 255.0
            face_resized = np.reshape(face_resized, (1, 48, 48, 1))

            # Predict emotion (verbose=0 hides progress lines)
            prediction = model.predict(face_resized, verbose=0)
            predicted_class = np.argmax(prediction)

            # Add to recent predictions for stability
            recent_predictions.append(predicted_class)
            most_common_class = Counter(recent_predictions).most_common(1)[0][0]
            emotion = emotion_labels[most_common_class]

            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        except Exception as e:
            print("Error processing face:", e)
            continue

    # Show frame
    cv2.imshow("Real-Time Emotion Detector", frame)

    # Quit on 'Q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


