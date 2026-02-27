import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
image_size=64
base_path = r"C:\Users\VICTUS\Downloads\archive (3)\train"
images = []
labels = []
label_dict={
    "Open":0 ,
    "Closed":1 ,
}
for folder_name ,label in label_dict.items():
    folder_path = os.path.join(base_path, folder_name)
    for file in os.listdir(folder_path):
        if file.endswith(".jpg") or file.endswith(".png"):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (image_size, image_size))
            images.append(img)
            labels.append(label)
x=np.array(images)/255.0 #scaling
y=np.array(labels)
print("Total number of images: ",len(x))
print("Total number of labels: ",len(y))
print(np.bincount(y))
X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)
model=Sequential(
    [
        Conv2D(32,(3,3), activation='relu', input_shape=(image_size,image_size,3)),
        MaxPooling2D(pool_size=(2,2)),
        Conv2D(64,(3,3), activation='relu'),
        MaxPooling2D(pool_size=(2,2)),
        Conv2D(128,(3,3), activation='relu'),
        MaxPooling2D(pool_size=(2,2)),
        Flatten(),
        Dense(128,activation='relu'),
        Dropout(0.5),
        Dense(1,activation='sigmoid'),
    ]
)
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
history= model.fit(
    X_train,
    y_train,
    epochs=15,
    verbose=1,
    batch_size=32 ,
    validation_split=0.2
)
y_pred= (model.predict(X_test)>0.5).astype(int)
#confusion matrix :
cm = confusion_matrix(y_test, y_pred)
print("confusion matrix:",cm)
#  Accuracy chart
plt.plot(history.history['accuracy'], label=' train accuracy')
plt.plot(history.history['val_accuracy'], label=' val accuracy')
plt.title('accuracy over epochs')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend()
plt.show()
# Loss chart
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

model.save("eye_model.h5")
print("Model saved successfully!")

import cv2
import numpy as np
from tensorflow.keras.models import load_model



model = load_model("eye_model.h5")

def predict_eye(image_path):
    # 1️⃣ قراءة الصورة
    img = cv2.imread(image_path)
    if img is None:
        print("الصورة مش موجودة أو path خطأ!")
        return

    # 2️⃣ إعادة تحجيم لتتناسب مع المودل
    img = cv2.resize(img, (64, 64))

    # 3️⃣ تحويل القيم بين 0 و 1
    img = img / 255.0

    # 4️⃣ إضافة بعد batch
    img = np.expand_dims(img, axis=0)

    # 5️⃣ التنبؤ
    pred = model.predict(img)[0][0]

    
    if pred > 0.5:
        print(f"Prediction: Closed Eye ({pred:.2f})")
    else:
        print(f"Prediction: Open Eye ({pred:.2f})")



predict_eye(r"C:\Users\VICTUS\Downloads\closeeye.jpg")