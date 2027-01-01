"""Run the notebook 04 food classifier experiments from this directory."""
import copy
import numpy as np
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/pizza_steak_sushi"
CHECKPOINT = ROOT / "models/04_food_classifier.pt"


class FoodCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (24, 48, 64):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                  nn.Dropout(0.2), nn.Linear(256, 3))

    def forward(self, x):
        return self.head(self.features(x))


def make_model(kind):
    if kind == "FoodCNN":
        return FoodCNN()
    layers = []
    channels = 3
    for _ in range(2):
        for _ in range(2):
            layers.extend([nn.Conv2d(channels, 10, 3, padding=1), nn.ReLU()])
            channels = 10
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(2560, 3))


def preprocess(image):
    return torch.from_numpy(np.array(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))).permute(2, 0, 1).float() / 255


def load_data(split, classes):
    images, labels = [], []
    for label, name in enumerate(classes):
        for path in sorted((DATA / split / name).glob("*.jpg")):
            with Image.open(path) as image:
                images.append(preprocess(image))
            labels.append(label)
    return torch.stack(images), torch.tensor(labels)


@torch.inference_mode()
def evaluate(model, images, labels):
    model.eval()
    logits = torch.cat([model(x) for x in images.split(32)])
    predictions = logits.argmax(1)
    return (nn.functional.cross_entropy(logits, labels).item(),
            int((predictions == labels).sum()),
            torch.bincount(3 * labels + predictions, minlength=9).reshape(3, 3).tolist())


def main():
    torch.set_num_threads(4)
    classes = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
    images, labels = load_data("train", classes)
    rng = random.Random(42)
    valid = sorted(i for k in range(3) for i in rng.sample(
        (labels == k).nonzero().flatten().tolist(), 15))
    train = sorted(set(range(len(images))) - set(valid))
    best = None
    # Short baseline, longer TinyVGG, then three pooled CNN configurations.
    for run, (kind, opt, lr, batch, epochs) in enumerate([
        ("TinyVGG", "Adam", .001, 32, 5), ("TinyVGG", "Adam", .001, 16, 35),
        ("FoodCNN", "AdamW", .001, 16, 40), ("FoodCNN", "AdamW", .0004, 24, 45),
        ("FoodCNN", "SGD", .025, 16, 45)]):
        torch.manual_seed(42)
        model = make_model(kind)
        optimizer = (torch.optim.SGD(model.parameters(), lr=lr, momentum=.9)
                     if opt == "SGD" else getattr(torch.optim, opt)(model.parameters(), lr=lr))
        local = None
        for epoch in range(1, epochs + 1):
            model.train()
            for ids in torch.tensor(train)[torch.randperm(len(train))].split(batch):
                x = images[ids]
                if kind == "FoodCNN":
                    flip = torch.rand(len(ids)) < .5
                    x[flip] = x[flip].flip([-1])
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x), labels[ids])
                loss.backward()
                optimizer.step()
            val_loss, correct, _ = evaluate(model, images[valid], labels[valid])
            score = (correct, -val_loss)
            if local is None or score > local[0]:
                local = (score, epoch, copy.deepcopy(model.state_dict()))
        print(kind, opt, lr, batch, epochs, "best epoch", local[1], "validation", local[0], flush=True)
        if run == 0:
            baseline = copy.deepcopy(model)
        if best is None or local[0] > best[0]:
            best = (local[0], dict(kind=kind, classes=classes, state=local[2], epoch=local[1],
                                   optimizer=opt, lr=lr, batch=batch))
    CHECKPOINT.parent.mkdir(exist_ok=True)
    torch.save(best[1], CHECKPOINT)
    winner = make_model(best[1]["kind"])
    winner.load_state_dict(torch.load(CHECKPOINT, weights_only=True)["state"])
    test = load_data("test", classes)
    for name, model in [("baseline", baseline), ("selected", winner)]:
        print(name, "test loss, correct, confusion", evaluate(model, *test), flush=True)


if __name__ == "__main__":
    main()

