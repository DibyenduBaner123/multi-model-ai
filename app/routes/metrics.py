from fastapi import APIRouter
import json

router = APIRouter()

@router.get("/metrics")
def get_metrics():
    try:
        with open("metrics/metrics.json") as f:
            data = json.load(f)
        return data
    except:
        return {"error": "metrics.json not found"}