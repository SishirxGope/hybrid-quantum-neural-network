# Hybrid Quantum-Classical Neural Network: One Autograd Graph Across Both Worlds

## Abstract
This project builds the **NISQ-era workhorse architecture** — a classical neural network with a quantum circuit embedded as one of its layers — and trains it end-to-end in PyTorch. A classical feature extractor compresses each input, a quantum layer (`qml.qnn.TorchLayer`) mixes those features in a $2^n$-dimensional Hilbert space, and a classical head produces the class logits. Crucially, gradients from the cross-entropy loss propagate through the classical head, through the quantum circuit's gate angles, and back into the classical extractor as a *single* autograd graph. On a 4-class handwritten-digit task the hybrid network reaches **98.2% test accuracy** at ~1,140 parameters, slightly ahead of an all-classical network of identical shape (96.3%). The point is not a dramatic quantum speedup but a working, trainable pipeline in which classical and quantum layers are interchangeable `nn.Module`s.

---

## 1. Introduction
Near-term quantum hardware is small and noisy, so the practical pattern is not "all-quantum" but **hybrid**: let classical layers do the heavy lifting (feature extraction, dimensionality reduction) and insert a quantum circuit where its high-dimensional state space might help. The engineering challenge is making the two halves train together.

PennyLane's `TorchLayer` solves this by wrapping a QNode as a standard PyTorch module. The forward pass runs the circuit; the backward pass computes $\partial\langle Z\rangle/\partial\theta$ (on a simulator, by backpropagation; on hardware, by the parameter-shift rule) and hands it to PyTorch's autograd, which stitches it into the surrounding classical graph. The whole model is then just:

```
input → Linear → ReLU → Linear → tanh → [Quantum layer] → Linear → logits
```

and is trained with the same `Adam` + `CrossEntropyLoss` one would use for any classical network.

---

## 2. Methodology
- **Task:** handwritten digits 0–3 from `sklearn.load_digits` (8×8 images, 64 features, 4 classes), standardized.
- **Hybrid model:** `Linear(64→16) → ReLU → Linear(16→4) → tanh` (features bounded for angle embedding, scaled to $[-\pi,\pi]$) → **quantum layer** (4 qubits: `AngleEmbedding` + 3 `BasicEntanglerLayers`, output = 4 Pauli-$Z$ expectations) → `Linear(4→4)`.
- **Classical control:** identical architecture with the quantum layer replaced by `Linear(4→4) → tanh`, giving essentially the same parameter count.
- **Training:** full-batch Adam, 40 epochs, cross-entropy loss.

![Quantum layer](fig1_quantum_layer.png)
*Figure 1: The quantum layer. Classical features are angle-embedded, mixed by trainable entangling layers, and read out as one expectation per qubit — a differentiable `nn.Module`.*

---

## 3. Results

*Table 1: Final performance (4-class digits, 30% test split).*
| Model | Test accuracy | Trainable parameters |
| :--- | :---: | :---: |
| **Hybrid (classical→quantum→classical)** | **0.982** | 1140 |
| All-classical (same shape) | 0.963 | 1148 |

![Training](fig2_training.png)
*Figure 2: End-to-end training. The hybrid (purple) starts more slowly — the quantum layer takes ~10 epochs to "warm up" from its small initial angles — then overtakes the classical network (gray), finishing at lower loss and higher test accuracy. That the hybrid trains at all confirms gradients propagate correctly through the quantum circuit.*

![Confusion matrix](fig3_confusion.png)
*Figure 3: The hybrid network's test-set confusion matrix is almost perfectly diagonal — only a handful of digits are misclassified.*

![Comparison](fig4_comparison.png)
*Figure 4: Hybrid vs all-classical at matched size: comparable parameter counts, with the hybrid slightly ahead on accuracy for this task and seed.*

---

## 4. Discussion
The result to take seriously is the *plumbing*, not the two-point accuracy gap. A quantum circuit and a linear layer are, from PyTorch's perspective, both just modules with a forward and a backward; swapping one for the other required changing a single line. This interoperability is what makes hybrid models the realistic near-term path — every mature tool for data loading, optimization, batching, and regularization comes along for free, and the quantum circuit is dropped in exactly where its expressivity is wanted.

The training dynamics (Figure 2) are worth reading honestly. The hybrid's slow start is expected: the quantum weights are initialized near zero so the layer begins close to the identity and must build up useful entanglement before it contributes, whereas the classical layer is productive immediately. Once warmed up, the quantum layer's $2^n$-dimensional feature mixing lets the model reach a lower loss. I would not over-claim from a $0.982$ vs $0.963$ gap on one seed — it is a *competitive*, not decisively superior, result, and that is the honest state of hybrid QML on small classical tasks today. The genuine value is architectural flexibility and the (as-yet-unrealized at scale) possibility that the quantum layer accesses correlations a same-size classical layer cannot.

This project is where the series' threads converge: the angle-embedding of Projects 03–05, the entangling ansatz of Project 02, and the parameter-shift gradients of Project 02 — now packaged as a layer inside a standard deep-learning pipeline.

---

## 5. How to Run
```bash
pip install pennylane torch scikit-learn matplotlib numpy
python experiment.py
```
Trains both networks in ~20 seconds and writes all four figures + `results_summary.txt`.

### File layout
| File | Contents |
| :--- | :--- |
| `hybrid.py` | `HybridNet` (with `TorchLayer`), `ClassicalNet` control, training loop |
| `experiment.py` | Digit data, training, confusion matrix, comparison figures |

---

## References
* Mari, A., Bromley, T. R., Izaac, J., Schuld, M., & Killoran, N. (2020). Transfer learning in hybrid classical-quantum neural networks. *Quantum*, 4, 340.
* Bergholm, V., et al. (2018). PennyLane: Automatic differentiation of hybrid quantum-classical computations. *arXiv:1811.04968*.
* Abbas, A., Sutter, D., Zoufal, C., Lucchi, A., Figalli, A., & Woerner, S. (2021). The power of quantum neural networks. *Nature Computational Science*, 1, 403–409.
