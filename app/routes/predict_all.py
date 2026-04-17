from fastapi import APIRouter, UploadFile
from PIL import Image

from app.utils.preprocessing import preprocess_image
from app.services.inference import InferenceService
from app.models.model_router import ModelRouter

router = APIRouter()

model_router = ModelRouter()
service = InferenceService(model_router)

@router.post("/predict_all")
async def predict_all(file: UploadFile):
    image = Image.open(file.file)
    tensor = preprocess_image(image)

    results = service.predict_all(tensor)

    return results