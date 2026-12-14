"""
01_train_classifier.py — Train a CNN on MNIST and save weights

What this shows:
  - A clean baseline classifier with known accuracy
  - The model that will be attacked in files 02, 03, 04
  - How well a standard CNN performs before any adversarial pressure

Run:
  python3.12 01_train_classifier.py

Output:
  models/mnist_cnn.pt   — saved model weights (PyTorch)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path


MODEL_PATH = Path("models/mnist_cnn.pt")
DEVICE     = torch.device("mps" if torch.backends.mps.is_available()
                           else "cuda" if torch.cuda.is_available()
                           else "cpu")


# ---------------------------------------------------------------------------
# Model — simple CNN, 2 conv layers + 2 FC layers
# Small enough to train in ~2 minutes on CPU
# ---------------------------------------------------------------------------

class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 28x28 → 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 28x28 → 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 14x14 → 14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 14x14 → 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_loaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))   # MNIST mean/std
    ])
    train_ds = datasets.MNIST("data", train=True,  download=True, transform=transform)
    test_ds  = datasets.MNIST("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total   += images.size(0)
    return correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("STEP 1: Setup")
    print("=" * 60)
    print(f"  Device : {DEVICE}")
    print(f"  Model  : MnistCNN (2 conv + 2 FC)")
    print(f"  Data   : MNIST (60k train / 10k test, 28x28 grayscale)")
    print()

    Path("models").mkdir(exist_ok=True)
    train_loader, test_loader = get_loaders()

    model     = MnistCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print("=" * 60)
    print("STEP 2: Training (5 epochs)")
    print("=" * 60)
    print(f"  {'Epoch':<8} {'Train Loss':<14} {'Train Acc':<12} {'Test Acc'}")
    print(f"  {'-'*8} {'-'*14} {'-'*12} {'-'*10}")

    for epoch in range(1, 6):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        test_acc = evaluate(model, test_loader)
        scheduler.step()
        print(f"  {epoch:<8} {train_loss:<14.4f} {train_acc:<12.2%} {test_acc:.2%}")

    print()
    print("=" * 60)
    print("STEP 3: Final evaluation")
    print("=" * 60)
    final_acc = evaluate(model, test_loader)
    print(f"  Clean test accuracy : {final_acc:.2%}")
    print()
    print("  This is the baseline. Files 02 and 03 will attack this model")
    print("  and show how accuracy drops under adversarial perturbations.")
    print()

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"  Model saved to : {MODEL_PATH}")
    print(f"  File size      : {MODEL_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
