import os
import torch
import gdown
from torchvision import models
import torch.nn as nn

def load_vgg():
    path = "weights/vgg.pth"

    if not os.path.exists(path):
        os.makedirs("weights", exist_ok=True)
        url = "https://drive.google.com/uc?id=1mniQWSmZlRK-4z01VXi70VwmS1nL8qs_"
        gdown.download(url, path, quiet=False)

    model = models.vgg16()
    model.classifier[6] = nn.Linear(4096, 10)

    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    return model