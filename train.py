import os
import cv2
import joblib
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "Train"

MODEL_PATH = BASE_DIR / "Plant_Disease_Model.pkl"

X = []
y = []

print("Loading images...")


for disease in os.listdir(DATASET_PATH):

    disease_path = os.path.join(DATASET_PATH, disease)

    if not os.path.isdir(disease_path):
        continue

    print(f"Reading {disease}")

    for image_name in os.listdir(disease_path):

        image_path = os.path.join(disease_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        
        image = cv2.resize(image, (64, 64))

        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        
        features = image.flatten()

        X.append(features)
        y.append(disease)


X = np.array(X)
y = np.array(y)

print("Total Images:", len(X))


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Model...")

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training Completed!")


predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy : {accuracy*100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))


joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully!")