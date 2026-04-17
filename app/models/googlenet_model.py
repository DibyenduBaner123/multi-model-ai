from torchvision.models import googlenet, GoogLeNet_Weights
import torch.nn as nn
import torch

def load_googlenet(num_classes=10):
    model = googlenet(weights=GoogLeNet_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load("weights/googlenet.pth", map_location="cpu"))
    model.eval()
    return model