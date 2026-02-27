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
