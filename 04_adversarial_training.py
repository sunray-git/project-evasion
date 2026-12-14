"""
04_adversarial_training.py — Defend via adversarial training

What this shows:
  - Adversarial training: mix clean + PGD examples during training
  - The robust model resists attacks the standard model cannot
  - The defence cost: slight drop in clean accuracy, big gain in robustness
  - Final scorecard: standard vs robust model across all attack conditions

Adversarial training (Madry et al. 2018):
  For each batch:
    1. Generate PGD adversarial examples from the batch
    2. Train on the adversarial examples (not the originals)
  The model learns decision boundaries that are robust to perturbations.

Run:
  python3.12 04_adversarial_training.py

Output:
  models/mnist_cnn_robust.pt     — robust model weights
  results/scorecard.png          — final comparison chart
  results/scorecard.txt          — text scorecard
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset

from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import ProjectedGradientDescent
from art.defences.trainer import AdversarialTrainer

import importlib
_m = importlib.import_module("01_train_classifier")
MnistCNN = _m.MnistCNN
DEVICE   = _m.DEVICE


STANDARD_MODEL_PATH = Path("models/mnist_cnn.pt")
ROBUST_MODEL_PATH   = Path("models/mnist_cnn_robust.pt")
RESULTS_DIR         = Path("results")

EPOCHS      = 5
BATCH_SIZE  = 128
PGD_EPS     = 0.3
PGD_STEPS   = 10     # fewer steps during training for speed
PGD_ALPHA   = 0.01


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def get_numpy_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST("data", train=True,  download=True, transform=transform)
    test_ds  = datasets.MNIST("data", train=False, download=True, transform=transform)

    # Convert to numpy for ART
    train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=len(test_ds),  shuffle=False)

    x_train, y_train = next(iter(train_loader))
    x_test,  y_test  = next(iter(test_loader))

    return (x_train.numpy().astype(np.float32),
            y_train.numpy(),
            x_test.numpy().astype(np.float32),
            y_test.numpy())


def build_art_classifier(model, train=True):
    optimizer = optim.Adam(model.parameters(), lr=1e-3) if train else None
    return PyTorchClassifier(
        model=model,
        loss=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        input_shape=(1, 28, 28),
        nb_classes=10,
        clip_values=(-1.0, 2.0),
        device_type="cpu"
    )


# ---------------------------------------------------------------------------
# Evaluate accuracy under clean / FGSM / PGD conditions
# ---------------------------------------------------------------------------

def evaluate_robustness(classifier, x_test, y_test, label):
    from art.attacks.evasion import FastGradientMethod

    results = {}

    # Clean
    preds = classifier.predict(x_test)
    results["clean"] = np.mean(np.argmax(preds, axis=1) == y_test)

    # FGSM ε=0.3
    fgsm      = FastGradientMethod(estimator=classifier, eps=0.3)
    x_fgsm    = fgsm.generate(x=x_test[:500])
    preds     = classifier.predict(x_fgsm)
    results["fgsm_0.3"] = np.mean(np.argmax(preds, axis=1) == y_test[:500])

    # PGD ε=0.3
    pgd       = ProjectedGradientDescent(
        estimator=classifier, eps=0.3,
        eps_step=PGD_ALPHA, max_iter=40, targeted=False
    )
    x_pgd     = pgd.generate(x=x_test[:500])
    preds     = classifier.predict(x_pgd)
    results["pgd_0.3"] = np.mean(np.argmax(preds, axis=1) == y_test[:500])

    print(f"  [{label}]")
    print(f"    Clean accuracy   : {results['clean']:.2%}")
    print(f"    FGSM ε=0.3       : {results['fgsm_0.3']:.2%}")
    print(f"    PGD  ε=0.3       : {results['pgd_0.3']:.2%}")
    print()

    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_scorecard(standard_results, robust_results):
    conditions = ["clean", "fgsm_0.3", "pgd_0.3"]
    labels     = ["Clean", "FGSM ε=0.3", "PGD ε=0.3"]
    std_vals   = [standard_results[c] * 100 for c in conditions]
    rob_vals   = [robust_results[c]   * 100 for c in conditions]

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    bars1 = ax.bar(x - width/2, std_vals, width, label="Standard model",
                    color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width/2, rob_vals, width, label="Robust model (adv. training)",
                    color="#2ecc71", alpha=0.85)

    ax.bar_label(bars1, fmt="%.1f%%", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.1f%%", padding=3, fontsize=9)
    ax.axhline(y=10, color="gray", linestyle="--", alpha=0.4, label="Random chance")

    ax.set_xlabel("Evaluation condition", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Standard vs Robust Model — Adversarial Training Defence\n(MnistCNN, MNIST)",
                  fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    path = RESULTS_DIR / "scorecard.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def save_scorecard_text(standard_results, robust_results):
    lines = [
        "Adversarial Training — Final Scorecard",
        "=" * 50,
        f"{'Condition':<20} {'Standard':<12} {'Robust':<12} {'Improvement'}",
        "-" * 50,
    ]
    conditions = {
        "clean":    "Clean",
        "fgsm_0.3": "FGSM ε=0.3",
        "pgd_0.3":  "PGD  ε=0.3",
    }
    for key, label in conditions.items():
        std = standard_results[key]
        rob = robust_results[key]
        imp = rob - std
        lines.append(f"{label:<20} {std:<12.2%} {rob:<12.2%} {imp:+.2%}")

    lines += [
        "",
        "Key takeaway:",
        "Adversarial training trades a small clean accuracy loss",
        "for large robustness gains under attack.",
        "",
        f"PGD training eps : {PGD_EPS}",
        f"PGD training steps: {PGD_STEPS}",
        f"Training epochs  : {EPOCHS}",
    ]
    path = RESULTS_DIR / "scorecard.txt"
    path.write_text("\n".join(lines))
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("STEP 1: Load data and standard model")
    print("=" * 60)
    x_train, y_train, x_test, y_test = get_numpy_data()
    print(f"  Train : {len(x_train)} samples")
    print(f"  Test  : {len(x_test)} samples")
    print()

    std_model      = MnistCNN().to(DEVICE)
    std_model.load_state_dict(torch.load(STANDARD_MODEL_PATH, map_location=DEVICE))
    std_model.eval()
    std_classifier = build_art_classifier(std_model, train=False)

    print("=" * 60)
    print("STEP 2: Baseline — standard model robustness")
    print("=" * 60)
    standard_results = evaluate_robustness(std_classifier, x_test, y_test, "Standard model")

    print("=" * 60)
    print("STEP 3: Adversarial training")
    print("=" * 60)
    print(f"  Strategy : PGD adversarial training")
    print(f"  PGD eps  : {PGD_EPS}  (train on worst-case ε=0.3 perturbations)")
    print(f"  PGD steps: {PGD_STEPS} per batch")
    print(f"  Epochs   : {EPOCHS}")
    print()

    robust_model      = MnistCNN().to(DEVICE)
    robust_optimizer  = optim.Adam(robust_model.parameters(), lr=1e-3)
    robust_classifier = build_art_classifier(robust_model, train=True)

    # PGD attack used during training
    pgd_train = ProjectedGradientDescent(
        estimator=robust_classifier,
        eps=PGD_EPS,
        eps_step=PGD_ALPHA,
        max_iter=PGD_STEPS,
        targeted=False
    )

    trainer = AdversarialTrainer(robust_classifier, attacks=pgd_train, ratio=1.0)

    print("  Training (this takes a few minutes)...")
    trainer.fit(x_train, y_train, nb_epochs=EPOCHS, batch_size=BATCH_SIZE)
    print("  Training complete.")
    print()

    torch.save(robust_model.state_dict(), ROBUST_MODEL_PATH)
    print(f"  Robust model saved to: {ROBUST_MODEL_PATH}")
    print()

    print("=" * 60)
    print("STEP 4: Evaluate robust model")
    print("=" * 60)
    robust_classifier_eval = build_art_classifier(robust_model, train=False)
    robust_results = evaluate_robustness(
        robust_classifier_eval, x_test, y_test, "Robust model"
    )

    print("=" * 60)
    print("STEP 5: Save scorecard")
    print("=" * 60)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_scorecard(standard_results, robust_results)
    save_scorecard_text(standard_results, robust_results)

    print()
    print("=" * 60)
    print("FINAL SCORECARD")
    print("=" * 60)
    print(f"  {'Condition':<20} {'Standard':<12} {'Robust':<12} {'Gain'}")
    print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*8}")
    for key, label in [("clean","Clean"),("fgsm_0.3","FGSM ε=0.3"),("pgd_0.3","PGD ε=0.3")]:
        std = standard_results[key]
        rob = robust_results[key]
        print(f"  {label:<20} {std:<12.2%} {rob:<12.2%} {rob-std:+.2%}")
    print()
    print("  Adversarial training trades a small clean accuracy drop")
    print("  for significant robustness under attack — that is the")
    print("  core defence insight from Madry et al. 2018.")


if __name__ == "__main__":
    main()
