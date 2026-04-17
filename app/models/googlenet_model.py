import os
import torch
import gdown
from torchvision import models
import torch.nn as nn

def load_googlenet():
    path = "weights/googlenet.pth"

    if not os.path.exists(path):
        os.makedirs("weights", exist_ok=True)
        url = "https://drive.google.com/uc?id=1SqYXKDaDkgY_17qhjLGtXDC0q26qcTnV"
        gdown.download(url, path, quiet=False)

    # ✅ FIX HERE
    model = models.googlenet(aux_logits=False)
    model.fc = nn.Linear(1024, 10)

    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    return model