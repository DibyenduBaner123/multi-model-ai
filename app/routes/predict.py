from fastapi import APIRouter, UploadFile
from PIL import Image
from app.utils.preprocessing import preprocess_image
from app.services.inference import InferenceService
from app.models.model_router import ModelRouter

router = APIRouter()

model_router = ModelRouter()
service = InferenceService(model_router)

@router.post("/predict/{model_name}")
async def predict(model_name: str, file: UploadFile):
    image = Image.open(file.file)
    tensor = preprocess_image(image)

    result = service.predict(tensor, model_name)

    return {"model": model_name, "prediction": result}