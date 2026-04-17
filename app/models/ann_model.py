import torch.nn as nn
import torch

class ANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3*64*64, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

def load_ann():
    model = ANN()
    model.load_state_dict(torch.load("weights/ann.pth", map_location="cpu"))
    model.eval()
    return model