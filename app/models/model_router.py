import torch
import torch.nn.functional as F

class ModelRouter:
    def __init__(self):
        from app.models.alexnet_model import load_alexnet
        from app.models.vgg_model import load_vgg
        from app.models.googlenet_model import load_googlenet
        from app.models.ann_model import load_ann

        self.models = {
            "alexnet": load_alexnet(),
            "vgg": load_vgg(),
            "googlenet": load_googlenet(),
            "ann": load_ann()
        }

    def predict(self, x, model_name):
        return self.models[model_name](x)

    # 🔥 ADD THIS
    def predict_all(self, x):
        results = {}

        for name, model in self.models.items():
            output = model(x)

            if isinstance(output, tuple):
                output = output[0]

            probs = F.softmax(output, dim=1)
            confidence, pred = torch.max(probs, 1)

            results[name] = {
                "prediction": pred.item(),
                "confidence": float(confidence.item())
            }

        return results