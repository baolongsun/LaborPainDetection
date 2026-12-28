"""Train a ResNet-34 image model for ordinal pain intensity classification.

Loss = weighted cross-entropy + weighted ordinal regression term.
Class weights are the inverse class frequencies of the training split,
normalized to sum to the number of classes.
"""

import argparse
import logging
import os
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


class ImageDataset(Dataset):
    """Dataset reading '<image_path> <label>' lines from a label file."""

    def __init__(self, label_file, root_dir="", transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                path, label = line.strip().split()
                self.samples.append((os.path.join(root_dir, path), int(label)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class WeightedOrdinalRegressionLoss(nn.Module):
    """Ordinal regression loss on the expected class score.

    Computes the expected pain score from the softmax probabilities and
    penalizes its distance to the true ordinal label (L1 or L2), weighted
    by per-class weights.
    """

    def __init__(self, class_weights=None, distance_power=2):
        super().__init__()
        self.class_weights = class_weights
        self.distance_power = distance_power

    def forward(self, logits, targets):
        num_classes = logits.size(1)
        probs = F.softmax(logits, dim=1)
        class_indices = torch.arange(num_classes, device=logits.device).float()
        pred_score = torch.sum(probs * class_indices, dim=1)
        true_score = targets.float()
        loss = torch.abs(pred_score - true_score) ** self.distance_power
        if self.class_weights is not None:
            loss = loss * self.class_weights[targets]
        return loss.mean()


class ResNetModel(nn.Module):
    """Pretrained ResNet-34 with a replaced classification head."""

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.model = models.resnet34(
            weights=models.ResNet34_Weights.DEFAULT if pretrained else None
        )
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def compute_class_weights(label_file, num_classes):
    """Inverse-frequency class weights, normalized to sum to num_classes."""
    counts = defaultdict(int)
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            counts[int(line.strip().split()[1])] += 1
    counts = torch.tensor([counts[c] for c in range(num_classes)], dtype=torch.float)
    weights = 1.0 / counts
    return weights / weights.sum() * num_classes


def train_model(model, dataloader, criterion, criterion_reg, optimizer, device,
                num_epochs, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model.to(device)
    best_loss = float("inf")

    for epoch in range(num_epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels) + criterion_reg(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / total
        logging.info(f"Epoch [{epoch + 1}/{num_epochs}] | "
                     f"Loss: {avg_loss:.4f} | Acc: {correct / total:.3f}")

        torch.save(model.state_dict(), os.path.join(save_dir, f"epoch_{epoch + 1}.pth"))
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))


def main():
    parser = argparse.ArgumentParser(description="ResNet-34 training")
    parser.add_argument("--label_file", required=True, help="training label file for one fold")
    parser.add_argument("--root_dir", default="", help="image root directory (empty for absolute paths)")
    parser.add_argument("--save_dir", required=True, help="checkpoint directory")
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(args.save_dir, "training.log")),
            logging.StreamHandler(),
        ],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.Resize((128, 171)),
        transforms.CenterCrop(112),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]),
    ])

    dataset = ImageDataset(args.label_file, root_dir=args.root_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True)

    weights = compute_class_weights(args.label_file, args.num_classes).to(device)

    model = ResNetModel(num_classes=args.num_classes, pretrained=True)
    criterion = nn.CrossEntropyLoss(weight=weights)
    criterion_reg = WeightedOrdinalRegressionLoss(class_weights=weights, distance_power=2)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_model(model, dataloader, criterion, criterion_reg, optimizer, device,
                args.epochs, args.save_dir)


if __name__ == "__main__":
    main()
