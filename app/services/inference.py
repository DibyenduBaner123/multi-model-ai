import torch
import torch.nn.functional as F

class InferenceService:
    def __init__(self, router):
        self.router = router

    def predict(self, image_tensor, model_name):
        output = self.router.predict(image_tensor, model_name)

        if isinstance(output, tuple):
            output = output[0]

        _, pred = torch.max(output, 1)
        return pred.item()

    # 🔥 ADD THIS FUNCTION
    def predict_all(self, image_tensor):
        return self.router.predict_all(image_tensor)