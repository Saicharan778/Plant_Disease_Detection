
import cv2
import joblib
from pathlib import Path
from disease_info import disease_info


BASE_DIR = Path(__file__).resolve().parent.parent


MODEL_PATH = BASE_DIR / "Plant_Disease_Model.pkl"

model = joblib.load(MODEL_PATH)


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

   
    prediction = model.predict(features)[0]

    
    if prediction in disease_info:
        description = disease_info[prediction]["description"]
        treatment = disease_info[prediction]["treatment"]
    else:
        description = "No description available."
        treatment = "No treatment available."

    return {
        "prediction": prediction,
        "description": description,
        "treatment": treatment
    }
