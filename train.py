import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_loaders
from app.model import get_model

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load datasets
train_loader, val_loader, _ = get_loaders()

# Load model
model = get_model().to(device)

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

# Number of epochs
epochs = 5

# Track best validation accuracy
best_accuracy = 0.0

for epoch in range(epochs):

    #############################
    # Training
    #############################

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total

    #############################
    # Validation
    #############################

    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)

            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    #############################
    # Save Best Model
    #############################

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(model.state_dict(), "best_model.pth")

    #############################
    # Print Results
    #############################

    print(f"\nEpoch [{epoch+1}/{epochs}]")

    print(f"Train Loss      : {running_loss:.4f}")

    print(f"Train Accuracy  : {train_accuracy:.2f}%")

    print(f"Validation Loss : {val_loss:.4f}")

    print(f"Validation Acc  : {val_accuracy:.2f}%")

print("\nTraining Finished!")

print(f"Best Validation Accuracy : {best_accuracy:.2f}%")