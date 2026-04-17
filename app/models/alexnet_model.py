from torchvision.models import alexnet, AlexNet_Weights
import torch.nn as nn
import torch

def load_alexnet(num_classes=10):
    model = alexnet(weights=AlexNet_Weights.DEFAULT)
    model.classifier[6] = nn.Linear(4096, num_classes)
    model.load_state_dict(torch.load("weights/alexnet.pth", map_location="cpu"))
    model.eval()
    return model