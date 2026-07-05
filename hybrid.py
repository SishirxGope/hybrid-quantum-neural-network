"""
hybrid.py — Hybrid Quantum-Classical Neural Network
====================================================

The NISQ-era workhorse: a classical neural network with a quantum circuit as
one of its layers, trained end-to-end by ordinary PyTorch autograd.

    input --> [classical dense + ReLU] --> [QUANTUM layer] --> [classical dense] --> logits

PennyLane's `qml.qnn.TorchLayer` wraps a QNode as an `nn.Module`, so gradients
flow from the classical loss, through the classical head, through the quantum
circuit's gate angles, and back into the classical feature extractor — one
autograd graph spanning both worlds.

The quantum layer: angle-embed the (bounded) classical features, apply trainable
entangling layers, and read one Pauli-Z expectation per qubit. It acts as a
fixed-width nonlinear feature-mixing layer living in a 2^n-dimensional space.
"""

import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

N_QUBITS = 4
Q_LAYERS = 3


def make_quantum_layer():
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch")
    def qnode(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
        qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    weight_shapes = {"weights": (Q_LAYERS, N_QUBITS)}
    return qml.qnn.TorchLayer(qnode, weight_shapes)


class HybridNet(nn.Module):
    """Classical feature extractor -> quantum layer -> classical classifier."""

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(in_features, 16), nn.ReLU(),
            nn.Linear(16, N_QUBITS), nn.Tanh(),        # bound features for angle embedding
        )
        self.quantum = make_quantum_layer()
        self.post = nn.Linear(N_QUBITS, n_classes)

    def forward(self, x):
        x = self.pre(x) * np.pi                          # scale to [-pi, pi]
        x = self.quantum(x)
        return self.post(x)


class ClassicalNet(nn.Module):
    """Identical architecture with the quantum layer replaced by a classical one."""

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(in_features, 16), nn.ReLU(),
            nn.Linear(16, N_QUBITS), nn.Tanh(),
        )
        self.mid = nn.Sequential(nn.Linear(N_QUBITS, N_QUBITS), nn.Tanh())
        self.post = nn.Linear(N_QUBITS, n_classes)

    def forward(self, x):
        return self.post(self.mid(self.pre(x)))


def train_model(model, Xtr, ytr, Xte, yte, epochs=40, lr=0.02, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"loss": [], "train_acc": [], "test_acc": []}
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(Xtr)
        loss = loss_fn(out, ytr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            hist["loss"].append(float(loss))
            hist["train_acc"].append(float((model(Xtr).argmax(1) == ytr).float().mean()))
            hist["test_acc"].append(float((model(Xte).argmax(1) == yte).float().mean()))
    return hist


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
