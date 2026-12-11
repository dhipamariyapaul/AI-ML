import cv2
import numpy as np
import os
import csv
from datetime import datetime

haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

face_cascade = cv2.CascadeClassifier(haar_file)

if face_cascade.empty():
    print("Error: Haar Cascade file not loaded!")
    exit()

datasets = 'datasets'

if not os.path.isdir(datasets):
    print("Error: Dataset folder not found!")
    exit()

images = []
labels = []
names = {}

id = 0

width, height = 130, 100

# Read images from dataset folders
for sub_data in os.listdir(datasets):

    path = os.path.join(datasets, sub_data)

    if not os.path.isdir(path):
        continue

    names[id] = sub_data

    for file in os.listdir(path):

        image_path = os.path.join(path, file)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (width, height))

        images.append(image)
        labels.append(id)

    id += 1

# Convert into NumPy arrays
images = np.array(images)
labels = np.array(labels)

if len(images) == 0:
    print("No training images found!")
    exit()

# Create face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Train the model
recognizer.train(images, labels)

print("Training completed!")

# Get today's date
today = datetime.now().strftime('%Y-%m-%d')

# Load already marked attendance from CSV
marked_names = set()

if os.path.exists('attendance.csv'):

    with open('attendance.csv', 'r', newline='') as file:

        reader = csv.reader(file)

        for row in reader:

            if len(row) >= 3:

                name, date, time = row[:3]

                if date == today:
                    marked_names.add(name)

print("Already marked today:", marked_names)

# Open webcam
webcam = cv2.VideoCapture(0)

if not webcam.isOpened():
    print("Camera not opening!")
    exit()

while True:

    ret, frame = webcam.read()

    if not ret:
        print("Cannot capture image!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (width, height))

        # Predict the face
        label, confidence = recognizer.predict(face)

        if confidence < 70:

            name = names[label]

            color = (0, 255, 0)

            # Mark attendance only once per day
            if name not in marked_names:

                now = datetime.now()

                date = now.strftime('%Y-%m-%d')
                time = now.strftime('%H:%M:%S')

                with open('attendance.csv', 'a', newline='') as file:

                    writer = csv.writer(file)

                    writer.writerow([name, date, time])

                marked_names.add(name)

                print(name, "Attendance marked!")

            #else:
                #print(name, "Attendance already marked today!")

        else:

            name = "Unknown"
            color = (0, 0, 255)

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        # Display name
        cv2.putText(
            frame,
            name,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

    cv2.imshow('Face Recognition', frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

webcam.release()
cv2.destroyAllWindows()