import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical



eye_model = load_model("eye_model.h5")
yawn_model = load_model("yawn_model.h5")

print("Eye & Yawn models loaded successfully.")



image_size_eye = 64
image_size_yawn = 160
base_path = r"C:\Users\VICTUS\Downloads\archive (5)"

label_dict = {
    "yawn": 2,       # High risk
    "no yawn": 0     # Safe
}

X_risk = []
y_risk = []

for folder_name, risk_label in label_dict.items():
    folder_path = os.path.join(base_path, folder_name)

    for file in os.listdir(folder_path):
        if file.endswith(".jpg") or file.endswith(".png"):

            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            # تجهيز صورة العيون
            eye_img = cv2.resize(img, (image_size_eye, image_size_eye))
            eye_input = np.expand_dims(eye_img / 255.0, axis=0)
            eye_prob = eye_model.predict(eye_input, verbose=0)[0][0]

            # تجهيز صورة التثاؤب
            yawn_img = cv2.resize(img, (image_size_yawn, image_size_yawn))
            yawn_input = np.expand_dims(yawn_img / 255.0, axis=0)
            yawn_prob = yawn_model.predict(yawn_input, verbose=0)[0][0]

            # تخزين النتائج
            X_risk.append([eye_prob, yawn_prob])
            y_risk.append(risk_label)

X_risk = np.array(X_risk)
y_risk = np.array(y_risk)

print("Risk dataset shape:", X_risk.shape)

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(
    X_risk, y_risk, test_size=0.2, random_state=42
)

# =========================================
# 3️⃣ بناء المودل الثالث
# =========================================

risk_model = Sequential([
    Dense(16, activation='relu', input_shape=(2,)),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')   # 3 درجات خطر
])

risk_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training Risk Model...")

risk_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    verbose=2
)

# =========================================
# 4️⃣ تقييم المودل الثالث
# =========================================

y_pred = np.argmax(risk_model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

risk_model.save("risk_model.h5")
print("Risk model saved successfully.")

# =========================================
# 5️⃣ اختبار بالكاميرا
# =========================================

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تجهيز للعين
    eye_img = cv2.resize(frame, (image_size_eye, image_size_eye))
    eye_input = np.expand_dims(eye_img / 255.0, axis=0)
    eye_prob = eye_model.predict(eye_input, verbose=0)[0][0]

    # تجهيز للفم
    yawn_img = cv2.resize(frame, (image_size_yawn, image_size_yawn))
    yawn_input = np.expand_dims(yawn_img / 255.0, axis=0)
    yawn_prob = yawn_model.predict(yawn_input, verbose=0)[0][0]

    # دخول على المودل الثالث
    risk_input = np.array([[eye_prob, yawn_prob]])
    risk_pred = np.argmax(risk_model.predict(risk_input, verbose=0))

    if risk_pred == 0:
        text = "SAFE"
        color = (0,255,0)
    elif risk_pred == 1:
        text = "MEDIUM RISK"
        color = (0,165,255)
    else:
        text = "HIGH RISK"
        color = (0,0,255)

    cv2.putText(frame, text, (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Driver Risk Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()