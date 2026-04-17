from torchvision.models import vgg16, VGG16_Weights
import torch.nn as nn
import torch

def load_vgg(num_classes=10):
    model = vgg16(weights=VGG16_Weights.DEFAULT)
    model.classifier[6] = nn.Linear(4096, num_classes)
    model.load_state_dict(torch.load("weights/vgg.pth", map_location="cpu"))
    model.eval()
    return model