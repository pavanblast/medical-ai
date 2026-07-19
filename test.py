import torch
from dataset import get_loaders
from app.model import get_model

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load only the test dataset
_, _, test_loader = get_loaders()

# Create model
model = get_model().to(device)

# Load best saved model
model.load_state_dict(torch.load("best_model.pth", map_location=device))

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"\nTest Accuracy : {accuracy:.2f}%")