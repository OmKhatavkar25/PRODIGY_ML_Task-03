import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

BASE_PATH = "PetImages"
CAT_PATH = os.path.join(BASE_PATH, "Cat")
DOG_PATH = os.path.join(BASE_PATH, "Dog")

IMG_SIZE = 128
MAX_PER_CLASS = 1000

X = []
y = []
paths = []

for i, file in enumerate(os.listdir(CAT_PATH)):
    if i >= MAX_PER_CLASS:
        break
    img_path = os.path.join(CAT_PATH, file)
    img = cv2.imread(img_path)
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    features = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    X.append(features)
    y.append(0)
    paths.append(img_path)

for i, file in enumerate(os.listdir(DOG_PATH)):
    if i >= MAX_PER_CLASS:
        break
    img_path = os.path.join(DOG_PATH, file)
    img = cv2.imread(img_path)
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    features = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    X.append(features)
    y.append(1)
    paths.append(img_path)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
    X, y, paths, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

svm = SVC(kernel="linear", C=1)
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)
print(accuracy_score(y_test, y_pred))

shown_cat = 0
shown_dog = 0

for i in range(len(X_test)):
    if shown_cat == 3 and shown_dog == 3:
        break

    if y_test[i] == 0 and shown_cat < 3:
        shown_cat += 1
    elif y_test[i] == 1 and shown_dog < 3:
        shown_dog += 1
    else:
        continue

    img = cv2.imread(paths_test[i])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    pred_label = "Cat" if y_pred[i] == 0 else "Dog"
    true_label = "Cat" if y_test[i] == 0 else "Dog"

    plt.imshow(img)
    plt.title(f"predicted: {pred_label} | actual: {true_label}")
    plt.axis("off")
    plt.show()
