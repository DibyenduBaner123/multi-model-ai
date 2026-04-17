from PIL import Image
import torchvision.transforms as transforms

from PIL import ImageOps
import torchvision.transforms as transforms
import numpy as np

def preprocess_image(image):
    # Convert to grayscale
    image = image.convert("L")

    # 🔥 AUTO-INVERSION LOGIC (BONUS)
    img_array = np.array(image)
    if np.mean(img_array) > 127:
        image = ImageOps.invert(image)

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    return transform(image).unsqueeze(0)