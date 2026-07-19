import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

from app.model import get_model

# ------------------------
# Device
# ------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------
# Load model
# ------------------------

model = get_model().to(device)

model.load_state_dict(
    torch.load("best_model.pth", map_location=device)
)

model.eval()

# ------------------------
# Class names
# ------------------------

classes = [
    "NORMAL",
    "PNEUMONIA"
]

# ------------------------
# Image path
# ------------------------

image_path = "sample.jpg"

# ------------------------
# Transform
# ------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------
# Load image
# ------------------------

image = Image.open(image_path).convert("RGB")

input_tensor = transform(image).unsqueeze(0).to(device)

# ------------------------
# Prediction
# ------------------------

with torch.no_grad():

    outputs = model(input_tensor)

    probabilities = F.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probabilities, 1)

predicted_class = classes[predicted.item()]

confidence = confidence.item() * 100

# ------------------------
# Print results
# ------------------------

print("\nPrediction")
print("-------------------------")
print(f"Class      : {predicted_class}")
print(f"Confidence : {confidence:.2f}%")

# ------------------------
# Display image
# ------------------------

plt.imshow(image)
plt.axis("off")

plt.title(
    f"{predicted_class}\nConfidence: {confidence:.2f}%"
)

plt.show()