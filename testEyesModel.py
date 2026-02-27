import cv2
import numpy as np
from tensorflow.keras.models import load_model
model = load_model("eye_model.h5")
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(roi_gray)
        for (ex, ey, ew, eh) in eyes:
            eye_img = roi_color[ey:ey + eh, ex:ex + ew]
            eye_img = cv2.resize(eye_img, (64, 64))
            eye_input = eye_img / 255.0
            eye_input = np.expand_dims(eye_input, axis=0)

            pred = model.predict(eye_input)[0][0]
            label = "Closed" if pred > 0.5 else "Open"
            color = (0, 0, 255) if pred > 0.5 else (0, 255, 0)
            cv2.putText(frame, label, (x + ex, y + ey - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), color, 2)
    if not ret:
        break

    # 1️⃣ إعادة تحجيم الصورة لتتناسب مع المودل
    img = cv2.resize(frame, (64, 64))
    img_input = img / 255.0
    img_input = np.expand_dims(img_input, axis=0)

    # 2️⃣ prediction
    pred = model.predict(img_input)[0][0]
    label = "Closed Eye" if pred > 0.5 else "Open Eye"

    # 3️⃣ رسم النص على الصورة
    color = (0, 0, 255) if pred > 0.5 else (0, 255, 0)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # 4️⃣ عرض الصورة
    cv2.imshow("Driver Monitor", frame)

    # الخروج بالضغط على 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()