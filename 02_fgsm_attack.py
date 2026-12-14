"""
02_fgsm_attack.py — Fast Gradient Sign Method (FGSM) attack via ART

What this shows:
  - How FGSM computes the gradient of the loss w.r.t the input image
  - How a single gradient step creates adversarial examples
  - How accuracy drops as epsilon (perturbation strength) increases
  - What adversarial examples actually look like (saved to results/)

FGSM (Goodfellow et al. 2014):
  x_adv = x + ε * sign(∇_x J(θ, x, y))

  One step in the direction that maximises loss.
  Fast but weaker than iterative attacks (see 03_pgd_attack.py).

Run:
  python3.12 02_fgsm_attack.py

Output:
  results/fgsm_accuracy.png         — accuracy vs epsilon curve
  results/fgsm_examples.png         — adversarial image grid
  results/fgsm_results.txt          — accuracy table
"""

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import FastGradientMethod

import importlib
_m = importlib.import_module("01_train_classifier")
MnistCNN = _m.MnistCNN
DEVICE   = _m.DEVICE


MODEL_PATH  = Path("models/mnist_cnn.pt")
RESULTS_DIR = Path("results")
EPSILONS    = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


# ---------------------------------------------------------------------------
# Load model + data
# ---------------------------------------------------------------------------

def load_model():
    model = MnistCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def get_test_data(n=1000):
    """Return n test images as numpy arrays (ART expects numpy)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_ds = datasets.MNIST("data", train=False, download=True, transform=transform)
    loader  = DataLoader(test_ds, batch_size=n, shuffle=False)
    images, labels = next(iter(loader))
    # ART expects (N, C, H, W) float32 numpy
    return images.numpy().astype(np.float32), labels.numpy()


# ---------------------------------------------------------------------------
# ART wrapper
# ---------------------------------------------------------------------------

def build_art_classifier(model):
    import torch.nn as nn
    criterion = nn.CrossEntropyLoss()
    classifier = PyTorchClassifier(
        model=model,
        loss=criterion,
        optimizer=None,           # attack only — no training
        input_shape=(1, 28, 28),
        nb_classes=10,
        clip_values=(-1.0, 2.0),  # normalised MNIST range
        device_type="cpu"
    )
    return classifier


# ---------------------------------------------------------------------------
# Attack
# ---------------------------------------------------------------------------

def run_fgsm(classifier, x_test, y_test):
    print("=" * 60)
    print("STEP 2: FGSM attack across epsilon range")
    print("=" * 60)
    print(f"  {'Epsilon':<10} {'Accuracy':<12} {'Drop from clean'}")
    print(f"  {'-'*10} {'-'*12} {'-'*16}")

    results    = {}
    clean_acc  = None
    adv_images = {}

    for eps in EPSILONS:
        if eps == 0.0:
            # Clean accuracy — no attack
            preds    = classifier.predict(x_test)
            acc      = np.mean(np.argmax(preds, axis=1) == y_test)
            clean_acc = acc
            drop     = 0.0
            adv_images[eps] = x_test[:10]
        else:
            attack   = FastGradientMethod(estimator=classifier, eps=eps)
            x_adv    = attack.generate(x=x_test)
            preds    = classifier.predict(x_adv)
            acc      = np.mean(np.argmax(preds, axis=1) == y_test)
            drop     = clean_acc - acc
            adv_images[eps] = x_adv[:10]

        results[eps] = acc
        print(f"  {eps:<10.2f} {acc:<12.2%} {drop:+.2%}")

    return results, adv_images, clean_acc


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_accuracy_curve(results):
    epsilons = list(results.keys())
    accs     = [results[e] * 100 for e in epsilons]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epsilons, accs, "o-", color="#e74c3c", linewidth=2, markersize=7)
    ax.fill_between(epsilons, accs, alpha=0.1, color="#e74c3c")
    ax.set_xlabel("Epsilon (perturbation strength)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("FGSM Attack — Accuracy vs Epsilon\n(MnistCNN, 1000 test samples)", fontsize=13)
    ax.set_ylim(0, 105)
    ax.axhline(y=10, color="gray", linestyle="--", alpha=0.5, label="Random chance (10%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = RESULTS_DIR / "fgsm_accuracy.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_examples(adv_images, y_test):
    """Show clean vs adversarial examples at key epsilons."""
    epsilons_to_show = [0.0, 0.1, 0.2, 0.3]
    n_images = 5

    fig, axes = plt.subplots(
        len(epsilons_to_show), n_images,
        figsize=(n_images * 2, len(epsilons_to_show) * 2.2)
    )

    for row, eps in enumerate(epsilons_to_show):
        imgs = adv_images[eps][:n_images]  # (5, 1, 28, 28)
        for col in range(n_images):
            ax  = axes[row, col]
            img = imgs[col, 0]  # (28, 28)
            ax.imshow(img, cmap="gray", vmin=img.min(), vmax=img.max())
            ax.axis("off")
            if col == 0:
                label = "Clean" if eps == 0.0 else f"ε={eps}"
                ax.set_ylabel(label, fontsize=10, rotation=0,
                               labelpad=40, va="center")

    fig.suptitle("FGSM Adversarial Examples — Clean vs Perturbed", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "fgsm_examples.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def save_results_table(results):
    path = RESULTS_DIR / "fgsm_results.txt"
    lines = [
        "FGSM Attack Results — MnistCNN on MNIST",
        "=" * 40,
        f"{'Epsilon':<10} {'Accuracy':<12} {'Drop'}",
        "-" * 40,
    ]
    clean_acc = results[0.0]
    for eps, acc in results.items():
        drop = clean_acc - acc
        lines.append(f"{eps:<10.2f} {acc:<12.2%} {drop:+.2%}")
    path.write_text("\n".join(lines))
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("STEP 1: Load model and test data")
    print("=" * 60)
    model      = load_model()
    x_test, y_test = get_test_data(n=1000)
    classifier = build_art_classifier(model)
    print(f"  Model     : MnistCNN (loaded from {MODEL_PATH})")
    print(f"  Test data : {len(x_test)} samples")
    print(f"  Shape     : {x_test.shape}  (N, C, H, W)")
    print()

    results, adv_images, clean_acc = run_fgsm(classifier, x_test, y_test)

    print()
    print("=" * 60)
    print("STEP 3: Save plots and results")
    print("=" * 60)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_accuracy_curve(results)
    plot_examples(adv_images, y_test)
    save_results_table(results)

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Clean accuracy        : {clean_acc:.2%}")
    print(f"  Accuracy at ε=0.1     : {results[0.1]:.2%}")
    print(f"  Accuracy at ε=0.3     : {results[0.3]:.2%}")
    print()
    print("  FGSM is a single-step attack — fast but weak.")
    print("  PGD (file 03) iterates multiple steps and is significantly stronger.")
    print()
    print("  What just happened:")
    print("  - ART computed ∇_x J(θ, x, y) for each test image")
    print("  - Scaled by ε and took the sign → perturbation δ")
    print("  - Added δ to original image → x_adv = x + ε·sign(∇_x J)")
    print("  - Each perturbed pixel moved at most ε in pixel space")
    print("  - To a human the image looks identical — to the model it doesn't")


if __name__ == "__main__":
    main()
