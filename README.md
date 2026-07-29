# qdiag

Encoding diagnostics for quantum machine learning feature maps, implementing the
measures from Zajac et al., *"The Inverse Born Rule Equivalence"*
([arXiv:2602.21350](https://arxiv.org/abs/2602.21350)):

| metric | meaning | reference |
|--------|---------|-----------|
| `C[Phi]` | phase complexity (global phase anchored) | Eq. 9 |
| `\|A_mu\|` | Berry connection magnitude (raw gauge) | Prop. 1 |
| `I[Phi]` | mode-wise mutual information, `sum_j S(rho_j)` | Eq. 10 |
| `regime` | verdict based on `C`: `Quantum` / `Classical` | — |

You define the encoding circuit yourself, pass the number of qubits and the
data, and the library computes all statistics on the **encoded states, before
any ansatz**. `C = 0` is a hard "no Type-B advantage"; `C > 0` is a necessary
(not sufficient) condition.

## Install

Directly from GitHub:

```bash
pip install git+https://github.com/YOUR_USERNAME/qdiag.git
```

A specific tag/version:

```bash
pip install git+https://github.com/YOUR_USERNAME/qdiag.git@v0.1.0
```

Or clone and install in editable mode for development:

```bash
git clone https://github.com/YOUR_USERNAME/qdiag.git
cd qdiag
pip install -e .
```

## Usage

```python
from qdiag import EncodingLab
import pennylane as qml
import numpy as np

lab = EncodingLab(n_qubits=4)

# A) register a bare gate sequence (no @qml.qnode, no return)
@lab.circuit("RY")
def _(x):
    for i in range(4):
        qml.RY(x[i], i)

@lab.circuit("SW")
def _(x):
    for i in range(4): qml.RY(x[i] / 2, i)
    for i in range(3): qml.IsingZZ(1.6, wires=[i, i + 1])
    for i in range(4): qml.RY(x[i] / 2, i)

# B) or register an existing qnode returning qml.state() (any qubit count)
dev = qml.device("default.qubit", wires=2)
@qml.qnode(dev)
def ryrx2(x):
    qml.RY(x[0], 0); qml.RX(x[1], 0)
    qml.RY(x[2], 1); qml.RX(x[3], 1)
    return qml.state()
lab.qnode("RYRX(2q)", ryrx2)

data = np.random.default_rng(0).uniform(-np.pi, np.pi, size=(20, 4))
lab.report(data)
```

```
encoding         C[Phi]   |A_mu|   I[Phi]   regime
--------------------------------------------------------
RY               0.0000   0.0000   0.0000   Classical
SW               0.3017   0.0445   1.1521   Quantum
RYRX(2q)         0.1512   0.1563   0.0000   Quantum
```

## Notes

- `C` is **anchored** (global phase removed), so a bare `RZ` correctly gives `C = 0`.
- `|A_mu|` is raw-gauge and has two traps (spurious `> 0` for a bare `RZ`; `= 0`
  for single-axis rotations despite `C > 0`), so the `regime` verdict uses `C` only.
- `I` can be `> 0` even for real encodings — classical correlations appearing as
  entanglement (`C = 0`, `I > 0` = "classical entangled").
- Diagnostics characterise the **encoding's potential**, not its fit to a dataset.

## License

MIT
