from fastapi import FastAPI, UploadFile, File
import requests
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image

app = FastAPI()

origins = [
    "http://localhost",
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Model = tf.keras.models.load_model("../training/keras_models/1/keras_model1.keras")
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
endpoint = "http://localhost:8501/v1/models/keras_model:predict"

@app.get("/ping")
async def ping():
    return "Hello, i am alive"

def read_file_as_image(data) -> np.ndarray:
    image = np.array(Image.open(BytesIO(data)))
    return image

@app.post("/predict")
async def predict(file: UploadFile=File(...)):
    image = read_file_as_image(await file.read())
    image_batch = np.expand_dims(image,0)
    json_data={
        "instances":image_batch.tolist()
    }
    response = requests.post(endpoint,json=json_data)
    predictions = response.json()["predictions"][0]
    predictions_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions)
    return{
        "class":predictions_class,
        "confidence":float(confidence)
    }

if __name__ =="__main__":
    uvicorn.run(app, host="localhost", port=8000)
    