
import cv2
import winsound

# Load Haar Cascade files
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

mouth_cascade = cv2.CascadeClassifier('haarcascade_mcs_mouth.xml')

# Counters
EYE_CLOSED_FRAMES = 20
YAWN_FRAMES = 2

eye_closed_counter = 0
yawn_counter = 0

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Eye detection
        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) == 0:
            eye_closed_counter += 1

            if eye_closed_counter >= EYE_CLOSED_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!",
                            (50,50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0,0,255), 2)
                winsound.Beep(1000, 500)

        else:
            eye_closed_counter = 0

            for (ex,ey,ew,eh) in eyes:
                cv2.rectangle(roi_color, (ex,ey),
                              (ex+ew,ey+eh), (0,255,0), 2)

        # Mouth detection
        mouths = mouth_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.5,
            minNeighbors=11,
            minSize=(30,30)
        )

        if len(mouths) > 0:
            yawn_counter += 1

            for (mx,my,mw,mh) in mouths:
                cv2.rectangle(roi_color, (mx,my),
                              (mx+mw,my+mh), (0,0,255), 2)

            if yawn_counter >= YAWN_FRAMES:
                cv2.putText(frame, "YAWNING ALERT!",
                            (50,100), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0,0,255), 2)
                winsound.Beep(1500, 500)

        else:
            yawn_counter = 0

    cv2.imshow('Drowsiness and Yawning Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

