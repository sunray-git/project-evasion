"""
03_pgd_attack.py — Projected Gradient Descent (PGD) attack via ART

What this shows:
  - PGD is FGSM repeated for N steps with projection back into the ε-ball
  - Same epsilon, dramatically lower accuracy than FGSM
  - Side-by-side comparison: clean vs FGSM vs PGD

PGD (Madry et al. 2018):
  x_0   = x + uniform noise in [-ε, ε]
  x_t+1 = Π_{x+S}( x_t + α * sign(∇_x J(θ, x_t, y)) )

  Π projects back into the ε-ball after each step.
  α = step size (typically ε/4).
  Considered the strongest first-order attack.

Run:
  python3.12 03_pgd_attack.py

Output:
  results/pgd_accuracy.png       — PGD accuracy vs epsilon
  results/comparison.png         — clean vs FGSM vs PGD side-by-side
  results/pgd_results.txt        — full accuracy table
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
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent

import importlib
_m = importlib.import_module("01_train_classifier")
MnistCNN = _m.MnistCNN
DEVICE   = _m.DEVICE


MODEL_PATH  = Path("models/mnist_cnn.pt")
RESULTS_DIR = Path("results")
EPSILONS    = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
PGD_STEPS   = 40      # iterations per sample
PGD_ALPHA   = 0.01    # step size per iteration


def load_model():
    model = MnistCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def get_test_data(n=1000):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_ds = datasets.MNIST("data", train=False, download=True, transform=transform)
    loader  = DataLoader(test_ds, batch_size=n, shuffle=False)
    images, labels = next(iter(loader))
    return images.numpy().astype(np.float32), labels.numpy()


def build_art_classifier(model):
    import torch.nn as nn
    classifier = PyTorchClassifier(
        model=model,
        loss=nn.CrossEntropyLoss(),
        optimizer=None,
        input_shape=(1, 28, 28),
        nb_classes=10,
        clip_values=(-1.0, 2.0),
        device_type="cpu"
    )
    return classifier


# ---------------------------------------------------------------------------
# Run both FGSM and PGD for comparison
# ---------------------------------------------------------------------------

def run_attacks(classifier, x_test, y_test):
    results = {"clean": {}, "fgsm": {}, "pgd": {}}
    adv_store = {"fgsm": {}, "pgd": {}}

    print("=" * 60)
    print("STEP 2: Run FGSM and PGD across epsilon range")
    print("=" * 60)
    print(f"  PGD config : {PGD_STEPS} steps, α={PGD_ALPHA}")
    print()
    print(f"  {'Epsilon':<10} {'Clean':<10} {'FGSM':<10} {'PGD':<10} {'PGD vs FGSM'}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")

    # Clean accuracy once
    preds     = classifier.predict(x_test)
    clean_acc = np.mean(np.argmax(preds, axis=1) == y_test)

    for eps in EPSILONS:
        if eps == 0.0:
            results["clean"][eps] = clean_acc
            results["fgsm"][eps]  = clean_acc
            results["pgd"][eps]   = clean_acc
            adv_store["fgsm"][eps] = x_test[:10]
            adv_store["pgd"][eps]  = x_test[:10]
            print(f"  {eps:<10.2f} {clean_acc:<10.2%} {clean_acc:<10.2%} {clean_acc:<10.2%} {'—'}")
        else:
            # FGSM
            fgsm_attack = FastGradientMethod(estimator=classifier, eps=eps)
            x_fgsm      = fgsm_attack.generate(x=x_test)
            fgsm_acc    = np.mean(np.argmax(classifier.predict(x_fgsm), axis=1) == y_test)

            # PGD
            pgd_attack  = ProjectedGradientDescent(
                estimator=classifier,
                eps=eps,
                eps_step=PGD_ALPHA,
                max_iter=PGD_STEPS,
                targeted=False
            )
            x_pgd       = pgd_attack.generate(x=x_test)
            pgd_acc     = np.mean(np.argmax(classifier.predict(x_pgd), axis=1) == y_test)

            diff = pgd_acc - fgsm_acc
            results["fgsm"][eps] = fgsm_acc
            results["pgd"][eps]  = pgd_acc
            adv_store["fgsm"][eps] = x_fgsm[:10]
            adv_store["pgd"][eps]  = x_pgd[:10]

            print(f"  {eps:<10.2f} {clean_acc:<10.2%} {fgsm_acc:<10.2%} {pgd_acc:<10.2%} {diff:+.2%}")

    return results, adv_store, clean_acc


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_comparison_curve(results):
    epsilons  = list(results["fgsm"].keys())
    fgsm_accs = [results["fgsm"][e] * 100 for e in epsilons]
    pgd_accs  = [results["pgd"][e]  * 100 for e in epsilons]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epsilons, fgsm_accs, "o-", color="#3498db", linewidth=2,
            markersize=7, label="FGSM (1 step)")
    ax.plot(epsilons, pgd_accs,  "s-", color="#e74c3c", linewidth=2,
            markersize=7, label=f"PGD ({PGD_STEPS} steps)")
    ax.axhline(y=10, color="gray", linestyle="--", alpha=0.5, label="Random chance (10%)")
    ax.fill_between(epsilons, pgd_accs, fgsm_accs, alpha=0.1, color="#9b59b6",
                    label="PGD stronger by this margin")
    ax.set_xlabel("Epsilon (perturbation strength)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("FGSM vs PGD — Accuracy under Attack\n(MnistCNN, 1000 test samples)", fontsize=13)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = RESULTS_DIR / "pgd_accuracy.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_visual_comparison(adv_store):
    """3 rows: clean / FGSM ε=0.3 / PGD ε=0.3, 5 images each."""
    fig, axes = plt.subplots(3, 5, figsize=(10, 7))
    rows = [
        ("Clean",          adv_store["fgsm"][0.0]),
        ("FGSM  ε=0.3",    adv_store["fgsm"][0.3]),
        (f"PGD  ε=0.3\n({PGD_STEPS} steps)", adv_store["pgd"][0.3]),
    ]
    for row_idx, (label, imgs) in enumerate(rows):
        for col in range(5):
            ax  = axes[row_idx, col]
            img = imgs[col, 0]
            ax.imshow(img, cmap="gray", vmin=img.min(), vmax=img.max())
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(label, fontsize=9, rotation=0,
                               labelpad=55, va="center")

    fig.suptitle("Visual Comparison — Clean vs FGSM vs PGD", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / "comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def save_results_table(results, clean_acc):
    lines = [
        "FGSM vs PGD Attack Results — MnistCNN on MNIST",
        f"PGD config: {PGD_STEPS} steps, alpha={PGD_ALPHA}",
        "=" * 50,
        f"{'Epsilon':<10} {'Clean':<10} {'FGSM':<10} {'PGD':<10} {'PGD-FGSM'}",
        "-" * 50,
    ]
    for eps in EPSILONS:
        f_acc = results["fgsm"][eps]
        p_acc = results["pgd"][eps]
        diff  = p_acc - f_acc
        lines.append(f"{eps:<10.2f} {clean_acc:<10.2%} {f_acc:<10.2%} {p_acc:<10.2%} {diff:+.2%}")
    path = RESULTS_DIR / "pgd_results.txt"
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
    print()

    results, adv_store, clean_acc = run_attacks(classifier, x_test, y_test)

    print()
    print("=" * 60)
    print("STEP 3: Save plots and results")
    print("=" * 60)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_comparison_curve(results)
    plot_visual_comparison(adv_store)
    save_results_table(results, clean_acc)

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Clean accuracy    : {clean_acc:.2%}")
    print(f"  FGSM at ε=0.3     : {results['fgsm'][0.3]:.2%}")
    print(f"  PGD  at ε=0.3     : {results['pgd'][0.3]:.2%}")
    print()
    print("  Why PGD is stronger than FGSM:")
    print("  FGSM takes one step in the gradient direction.")
    print("  PGD takes 40 steps, each projected back into the ε-ball.")
    print("  It finds a much stronger local maximum of the loss.")
    print()
    print("  Same epsilon, same pixel budget — PGD does far more damage.")
    print("  File 04 shows how adversarial training defends against both.")


if __name__ == "__main__":
    main()
