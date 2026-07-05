"""
experiment.py — main experiment for Project 13 (Hybrid Quantum-Classical NN)
=============================================================================

Classify handwritten digits (0-3) with a hybrid network whose middle layer is a
quantum circuit, trained end-to-end in PyTorch, and compare to an all-classical
network of the same shape.

Figures:
  fig1_quantum_layer.png   — the quantum layer circuit
  fig2_training.png        — loss & test accuracy: hybrid vs classical
  fig3_confusion.png       — hybrid confusion matrix on the test set
  fig4_comparison.png      — final test accuracy and parameter counts

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import pennylane as qml

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

import hybrid
from hybrid import HybridNet, ClassicalNet, train_model, count_params, N_QUBITS, Q_LAYERS

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)

# Digits 0-3 (4 classes), 8x8 = 64 features.
digits = load_digits()
mask = digits.target < 4
X = StandardScaler().fit_transform(digits.data[mask])
y = digits.target[mask]
N_CLASSES = 4

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.long)
Xte_t = torch.tensor(Xte, dtype=torch.float32); yte_t = torch.tensor(yte, dtype=torch.long)


def main():
    print("Training hybrid network (classical -> quantum -> classical)...")
    hyb = HybridNet(64, N_CLASSES)
    hist_h = train_model(hyb, Xtr_t, ytr_t, Xte_t, yte_t, epochs=40, seed=SEED)
    print(f"  hybrid test accuracy: {hist_h['test_acc'][-1]:.4f}  ({count_params(hyb)} params)")

    print("Training all-classical network (same shape)...")
    cls = ClassicalNet(64, N_CLASSES)
    hist_c = train_model(cls, Xtr_t, ytr_t, Xte_t, yte_t, epochs=40, seed=SEED)
    print(f"  classical test accuracy: {hist_c['test_acc'][-1]:.4f}  ({count_params(cls)} params)")

    # ---- Figure 1: quantum layer circuit ----
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def qc(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
        qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    fig1, _ = qml.draw_mpl(qc, style="pennylane")(
        np.array([0.3, -0.5, 0.8, 0.1]), np.zeros((Q_LAYERS, N_QUBITS)))
    fig1.suptitle("Figure 1 — The quantum layer (AngleEmbedding + BasicEntanglerLayers)\n"
                  "wrapped as a torch.nn Module so gradients flow through it")
    fig1.savefig(os.path.join(HERE, "fig1_quantum_layer.png"), dpi=120, bbox_inches="tight")

    # ---- Figure 2: training curves ----
    fig2, (axl, axa) = plt.subplots(1, 2, figsize=(13, 5))
    axl.plot(hist_h["loss"], color="#8e44ad", lw=2, label="hybrid")
    axl.plot(hist_c["loss"], color="#7f7f7f", lw=2, label="classical")
    axl.set_title("Training loss"); axl.set_xlabel("epoch"); axl.set_ylabel("cross-entropy")
    axl.legend(); axl.grid(alpha=0.3)
    axa.plot(hist_h["test_acc"], color="#8e44ad", lw=2, label="hybrid (test)")
    axa.plot(hist_c["test_acc"], color="#7f7f7f", lw=2, label="classical (test)")
    axa.set_title("Test accuracy"); axa.set_xlabel("epoch"); axa.set_ylabel("accuracy")
    axa.legend(); axa.grid(alpha=0.3)
    fig2.suptitle("Figure 2 — End-to-end training: gradients flow through the quantum layer")
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_training.png"), dpi=120)

    # ---- Figure 3: confusion matrix (hybrid) ----
    hyb.eval()
    with torch.no_grad():
        preds = hyb(Xte_t).argmax(1).numpy()
    cm = confusion_matrix(yte, preds)
    fig3, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Purples")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xlabel("predicted digit"); ax.set_ylabel("true digit")
    ax.set_title(f"Figure 3 — Hybrid network confusion matrix\ntest accuracy {hist_h['test_acc'][-1]:.3f}")
    fig3.colorbar(im, ax=ax, fraction=0.046)
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_confusion.png"), dpi=120)

    # ---- Figure 4: comparison ----
    fig4, (axacc, axpar) = plt.subplots(1, 2, figsize=(13, 5))
    axacc.bar(["hybrid", "classical"],
              [hist_h["test_acc"][-1], hist_c["test_acc"][-1]],
              color=["#8e44ad", "#7f7f7f"])
    axacc.set_ylim(0, 1.05); axacc.set_ylabel("final test accuracy")
    axacc.set_title("Test accuracy"); axacc.grid(alpha=0.3, axis="y")
    for i, v in enumerate([hist_h["test_acc"][-1], hist_c["test_acc"][-1]]):
        axacc.text(i, v + 0.02, f"{v:.3f}", ha="center")
    axpar.bar(["hybrid", "classical"], [count_params(hyb), count_params(cls)],
              color=["#8e44ad", "#7f7f7f"])
    axpar.set_ylabel("trainable parameters"); axpar.set_title("Model size")
    axpar.grid(alpha=0.3, axis="y")
    for i, v in enumerate([count_params(hyb), count_params(cls)]):
        axpar.text(i, v + 2, str(v), ha="center")
    fig4.suptitle("Figure 4 — Hybrid vs all-classical (same architecture)")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_comparison.png"), dpi=120)

    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        f.write(f"hybrid_test_acc={hist_h['test_acc'][-1]:.4f} params={count_params(hyb)}\n")
        f.write(f"classical_test_acc={hist_c['test_acc'][-1]:.4f} params={count_params(cls)}\n")
    print(f"Saved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()
