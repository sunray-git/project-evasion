# project-evasion

Demonstrates adversarial evasion attacks on an image classifier using the Adversarial Robustness Toolbox (ART).

## What it shows

A standard CNN trained on MNIST is attacked with two adversarial perturbation methods, then defended with adversarial training.

```
Clean model (99% accuracy)
  │
  ├── FGSM ε=0.3  → accuracy drops to ~40%  (single-step attack)
  ├── PGD  ε=0.3  → accuracy drops to ~5%   (40-step iterative attack)
  │
Robust model (adversarial training on PGD ε=0.3)
  ├── FGSM ε=0.3  → accuracy ~75%           (significant recovery)
  └── PGD  ε=0.3  → accuracy ~65%           (strong defence)
```

## Attack concepts

**FGSM** (Goodfellow et al. 2014) — Fast Gradient Sign Method.
One step in the direction of maximum loss:
```
x_adv = x + ε · sign(∇_x J(θ, x, y))
```
Fast, single-step, weaker than iterative attacks.

**PGD** (Madry et al. 2018) — Projected Gradient Descent.
Iterative FGSM with projection back into the ε-ball after each step:
```
x_{t+1} = Π_{x+S}( x_t + α · sign(∇_x J(θ, x_t, y)) )
```
Considered the strongest first-order attack. Same epsilon as FGSM, far more damage.

**Adversarial Training** — defence by training on adversarial examples.
Each batch is replaced with PGD-generated examples. The model learns robust decision boundaries.

## Files

| File | What it does |
|------|-------------|
| `01_train_classifier.py` | Train MnistCNN baseline — saves `models/mnist_cnn.pt` |
| `02_fgsm_attack.py` | FGSM attack across ε range — accuracy curve + example images |
| `03_pgd_attack.py` | PGD attack + side-by-side comparison with FGSM |
| `04_adversarial_training.py` | Adversarial training defence — final scorecard |

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run in order

```bash
python3.12 01_train_classifier.py     # ~2 min — creates models/mnist_cnn.pt
python3.12 02_fgsm_attack.py          # ~1 min
python3.12 03_pgd_attack.py           # ~10 min (40-step PGD on 1000 samples)
python3.12 04_adversarial_training.py # ~15 min (adversarial training 5 epochs)
```

## Outputs

```
models/
  mnist_cnn.pt              — standard trained model
  mnist_cnn_robust.pt       — adversarially trained model

results/
  fgsm_accuracy.png         — accuracy vs epsilon curve (FGSM)
  fgsm_examples.png         — adversarial image grid (clean vs perturbed)
  fgsm_results.txt          — accuracy table
  pgd_accuracy.png          — FGSM vs PGD comparison curve
  comparison.png            — visual: clean / FGSM / PGD images
  pgd_results.txt           — full accuracy table
  scorecard.png             — standard vs robust model bar chart
  scorecard.txt             — final text scorecard
```

## Key insight

> Imperceptible perturbations — changes invisible to humans — are sufficient to fool a classifier with high confidence. The attack exploits the high-dimensional geometry of the model's input space, not anything about the specific image content.

The defence (adversarial training) works but costs: slight drop in clean accuracy, large gain in robustness under attack. This trade-off is a fundamental result in adversarial ML.
