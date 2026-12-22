import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score


# 1. Device configuration

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# 2. Data preprocessing

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# 3. Load MNIST dataset

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# 4. DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))


# 5. CNN Architecture

class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(

            # Convolution Layer 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Convolution Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Flatten
            nn.Flatten(),

            # Fully Connected Layers
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),

            nn.Linear(128, 10)
        )

    def forward(self, x):

        return self.model(x)


# Initialize model

model = CNN().to(device)

print(model)


# 6. Loss Function and Optimizer

loss_function = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# 7. Training

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        # Move data to device
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        predictions = model(images)

        loss = loss_function(predictions, labels)

        # Backpropagation
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {avg_loss:.4f}"
    )


# 8. Model Evaluation

model.eval()

y_true = []
y_predicted = []

with torch.no_grad():

    for images, labels in test_loader:
        images = images.to(device)
        predictions = model(images)
        predicted_labels = torch.argmax(predictions, dim=1)
        y_true.extend(labels.numpy())
        y_predicted.extend(predicted_labels.cpu().numpy())



accuracy = accuracy_score(y_true, y_predicted)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%")



image, actual_label = test_dataset[0]

model.eval()

with torch.no_grad():

    image = image.unsqueeze(0).to(device)
    output = model(image)
    predicted_label = torch.argmax(output, dim=1).item()


print("\nActual digit:", actual_label)
print("Predicted digit:", predicted_label)


torch.save(model.state_dict(), "cnn_mnist.pth")
print("\nModel saved as cnn_mnist.pth")