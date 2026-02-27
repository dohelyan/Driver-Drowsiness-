import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

image_size = 224  # MobileNetV2 أفضل مع 224x224
base_path = r"C:\Users\VICTUS\Downloads\archive (5)"
images = []
labels = []
label_dict = {
    "yawn": 0,
    "no yawn": 1,
}

for folder_name, label in label_dict.items():
    folder_path = os.path.join(base_path, folder_name)
    for file in os.listdir(folder_path):
        if file.endswith(".jpg") or file.endswith(".png"):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (image_size, image_size))
            images.append(img)
            labels.append(label)

x = np.array(images) / 255.0
y = np.array(labels)

print("Total number of images:", len(x))
print("Distribution:", np.bincount(y))


X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", X_train.shape, "Test:", X_test.shape)

# حساب class weights لتحسين التوازن
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights))

# ------------------------
# 2️⃣ Data Augmentation
# ------------------------
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    brightness_range=[0.7,1.3],
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow(X_train, y_train, batch_size=32, subset='training')
val_gen = datagen.flow(X_train, y_train, batch_size=32, subset='validation')


base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(image_size,image_size,3))
for layer in base_model.layers:
    layer.trainable = False  # نجمد الـ base أولًا

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=45,
    class_weight=class_weights,
    verbose=2
)


for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_ft = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15,
    class_weight=class_weights,
    verbose=2
)

# ------------------------
# 6️⃣ Evaluation
# ------------------------
y_pred = (model.predict(X_test) > 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Accuracy chart
plt.plot(history.history['accuracy'] + history_ft.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'] + history_ft.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Loss chart
plt.plot(history.history['loss'] + history_ft.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'] + history_ft.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()


model.save("yawn_model.h5")
# ------------------------
# 7️⃣ Real-time Webcam Yawn Detection
# ------------------------
"""
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    mouth_roi = frame[int(h*0.55):int(h*0.8), int(w*0.25):int(w*0.75)]
    img = cv2.resize(mouth_roi, (224,224))
    img_input = np.expand_dims(img/255.0, axis=0)

    pred = model.predict(img_input)[0][0]
    label = "Yawn" if pred>0.5 else "No Yawn"
    color = (0,0,255) if pred>0.5 else (0,255,0)

    cv2.putText(frame, label, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.rectangle(frame, (int(w*0.25), int(h*0.55)), (int(w*0.75), int(h*0.8)), color, 2)

    cv2.imshow("Yawn Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break   

cap.release()
cv2.destroyAllWindows()
"""