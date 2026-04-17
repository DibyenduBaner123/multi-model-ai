import os
import torch
import gdown
import torch.nn as nn

class ANN(nn.Module):
    def __init__(self):
        super().__init__()

        # ✅ MATCH TRAINED MODEL
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12288, 256),   # 3*64*64 = 12288
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

def load_ann():
    path = "weights/ann.pth"

    if not os.path.exists(path):
        os.makedirs("weights", exist_ok=True)
        url = "https://drive.google.com/uc?id=1PEJg9CGOFTYCjtxzd2RXHMi0fCbFXJLr"
        gdown.download(url, path, quiet=False)

    model = ANN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    return model