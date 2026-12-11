
import cv2

# Load Haar Cascade files
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')
mouth_cascade = cv2.CascadeClassifier('haarcascade_mcs_mouth.xml')

# Check whether cascade files are loaded
if face_cascade.empty() or eye_cascade.empty() or mouth_cascade.empty():
    print("Error: Could not load Haar Cascade XML files.")
    exit()

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture video")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Extract face region
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detect eyes
        eyes = eye_cascade.detectMultiScale(roi_gray)

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(
                roi_color,
                (ex, ey),
                (ex + ew, ey + eh),
                (0, 255, 0),
                2
            )

        # Detect mouth
        mouths = mouth_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.5,
            minNeighbors=11,
            minSize=(30, 30)
        )

        for (mx, my, mw, mh) in mouths:
            cv2.rectangle(
                roi_color,
                (mx, my),
                (mx + mw, my + mh),
                (0, 0, 255),
                2
            )

    # Display output
    cv2.imshow('Face, Eye and Mouth Detection', frame)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()
