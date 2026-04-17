from fastapi import FastAPI

from app.routes.predict import router as predict_router
from app.routes.predict_all import router as predict_all_router
from app.routes.metrics import router as metrics_router

app = FastAPI()

# Register routes
app.include_router(predict_router)
app.include_router(predict_all_router)
app.include_router(metrics_router)

@app.get("/")
def home():
    return {"message": "Multi-model AI API is running 🚀"}