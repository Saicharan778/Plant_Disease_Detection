
import cv2
import joblib
from pathlib import Path
from disease_info import disease_info


BASE_DIR = Path(__file__).resolve().parent.parent


MODEL_PATH = BASE_DIR / "Plant_Disease_Model.pkl"

model = joblib.load(MODEL_PATH)
THRESHOLD = 0.7


def predict_disease(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "prediction": "Invalid Image",
            "description": "Image could not be read.",
            "treatment": "Please upload a valid image."
        }

   
    image = cv2.resize(image, (64, 64))

   
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    
    features = image.flatten().reshape(1, -1)

   
    probabilities = model.predict_proba(features)[0]

    confidence = max(probabilities)

    if confidence < THRESHOLD:
        prediction = "Invalid"
    else:
        prediction = model.classes_[probabilities.argmax()]

    description = disease_info[prediction]["description"]
    treatment = disease_info[prediction]["treatment"]

    return {
        "prediction": prediction,
        "description": description,
        "treatment": treatment,
        
    }
