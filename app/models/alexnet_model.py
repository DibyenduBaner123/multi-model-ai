import os
import torch
import gdown
from torchvision import models
import torch.nn as nn

def load_alexnet():
    path = "weights/alexnet.pth"

    if not os.path.exists(path):
        os.makedirs("weights", exist_ok=True)
        url = "https://drive.google.com/uc?id=16PmWZbw8uWkfVfCmxxIpesuV2Jgp4Z71"
        gdown.download(url, path, quiet=False)

    model = models.alexnet()
    model.classifier[6] = nn.Linear(4096, 10)

    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    return model