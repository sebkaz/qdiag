"""
qdiag — encoding diagnostics for quantum machine learning
=========================================================
Implements the encoding diagnostics from Zajac et al.,
"The Inverse Born Rule Equivalence" (arXiv:2602.21350v2):

    C[Phi]   phase complexity, with global phase anchored     [Eq. 9]
    |A_mu|   Berry connection magnitude (raw gauge)           [Prop. 1]
    I[Phi]   mode-wise mutual information = sum_j S(rho_j)     [Eq. 10]
    regime   verdict based on C (robust): "Quantum" / "Classical"

You define the encoding circuit yourself, pass the number of qubits and the
data, and the library computes all statistics on the encoded states (before
any ansatz).

Quick start
-----------
    from qdiag import EncodingLab
    import pennylane as qml
    import numpy as np

    lab = EncodingLab(n_qubits=4)

    # A) register a plain gate sequence (wires 0..n_qubits-1); no @qml.qnode, no return
    @lab.circuit("RY")
    def _(x):
        for i in range(4):
            qml.RY(x[i], i)

    # B) or register an existing qnode that returns qml.state()
    lab.qnode("MyEnc", my_qnode)

    data = np.random.default_rng(0).uniform(-np.pi, np.pi, size=(20, 4))
    lab.report(data)          # printed table
    res = lab.run(data)       # dict: name -> (C, |A|, I, regime)

Notes
-----
- C is ANCHORED (global phase removed), so a bare RZ correctly gives C = 0.
- |A_mu| is computed in the raw gauge; it has two traps: a bare RZ yields a
  spurious |A| > 0 (global phase), and single-axis rotations give |A| = 0 even
  when C > 0. The `regime` verdict therefore relies ONLY on C; |A| and I are
  informational columns.
- I is invariant to global phase (computed from rho) and can be > 0 even for
  real-valued encodings (classical correlations appearing as entanglement).
- These diagnostics characterise the ENCODING (its potential), not its fit to a
  particular dataset. C = 0 is a hard "no Type-B advantage"; C > 0 is a
  necessary, not sufficient, condition.
"""

import numpy as np
import pennylane as qml

__version__ = "0.1.0"
__all__ = [
    "EncodingLab",
    "anchor",
    "phase_complexity",
    "mode_mutual_info",
    "berry",
    "diagnostics",
]


# ----------------------------------------------------------------------
# metric functions (usable standalone)
# ----------------------------------------------------------------------
def anchor(psi):
    """Remove the global phase: rotate so the largest amplitude is real-positive."""
    k = np.argmax(np.abs(psi))
    return psi * np.exp(-1j * np.angle(psi[k]))


def phase_complexity(psi):
    """C for a single state (after anchoring). C = ||Im psi||^2 / ||psi||^2."""
    p = anchor(psi)
    return float(np.sum(p.imag ** 2) / (np.sum(np.abs(p) ** 2) + 1e-15))


def _entropy(rho):
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-12]
    return float(-np.sum(w * np.log(w)))


def mode_mutual_info(psi, nq):
    """I = sum_j S(rho_j) - S(rho); for a pure state S(rho) = 0."""
    t = psi.reshape([2] * nq)
    tot = 0.0
    for j in range(nq):
        # partial trace: qubit j vs the rest
        a = np.moveaxis(t, j, 0).reshape(2, -1)
        tot += _entropy(a @ a.conj().T)
    return max(tot, 0.0)   # entropy is non-negative


def berry(state_fn, x, eps=1e-3):
    """|A_mu| = mean_mu |<psi|d_mu psi>|; d_mu via central difference."""
    psi = state_fn(x)[0]
    vals = []
    for mu in range(len(x)):
        xp = np.array(x, dtype=float); xp[mu] += eps
        xm = np.array(x, dtype=float); xm[mu] -= eps
        dpsi = (state_fn(xp)[0] - state_fn(xm)[0]) / (2 * eps)
        vals.append(abs(np.vdot(psi, dpsi)))
    return float(np.mean(vals))


def diagnostics(state_fn, data, c_tol=1e-3):
    """Compute (C, |A|, I, regime) for a state_fn returning (psi, nq)."""
    C = np.mean([phase_complexity(state_fn(x)[0]) for x in data])
    I = np.mean([mode_mutual_info(*state_fn(x)) for x in data])
    A = np.mean([berry(state_fn, x) for x in data])
    regime = "Quantum" if C > c_tol else "Classical"   # verdict from C only (robust)
    return float(C), float(A), float(I), regime


# ----------------------------------------------------------------------
# main class
# ----------------------------------------------------------------------
class EncodingLab:
    """Registry of encodings + batch diagnostics.

    Parameters
    ----------
    n_qubits : int, optional
        Default qubit count used by :meth:`circuit` when not overridden.
    """

    def __init__(self, n_qubits=None):
        self.default_nq = n_qubits
        self.encodings = {}   # name -> state_fn returning (psi, nq)

    def circuit(self, name, n_qubits=None):
        """Decorator: register a bare gate sequence as an encoding.

        The decorated ``body(x)`` applies gates on wires 0..nq-1 and returns
        nothing; the library wraps it into a qnode returning ``qml.state()``.
        """
        nq = n_qubits or self.default_nq
        if nq is None:
            raise ValueError("Provide n_qubits (in the constructor or in circuit()).")
        dev = qml.device("default.qubit", wires=nq)

        def deco(body):
            @qml.qnode(dev)
            def qn(x):
                body(x)
                return qml.state()
            self.encodings[name] = lambda x: (np.asarray(qn(x)), nq)
            return body
        return deco

    def qnode(self, name, qnode_fn):
        """Register an existing qnode returning ``qml.state()``.

        The qubit count is inferred from the length of the returned state, so
        encodings on different numbers of qubits can coexist.
        """
        def sf(x):
            psi = np.asarray(qnode_fn(x))
            return psi, int(round(np.log2(len(psi))))
        self.encodings[name] = sf

    def run(self, data):
        """Return {name: (C, |A|, I, regime)} for all registered encodings."""
        data = np.asarray(data, dtype=float)
        return {name: diagnostics(sf, data) for name, sf in self.encodings.items()}

    def report(self, data):
        """Print a table of diagnostics and return the results dict."""
        res = self.run(data)
        print(f"{'encoding':14s} {'C[Phi]':>8s} {'|A_mu|':>8s} {'I[Phi]':>8s}   {'regime':10s}")
        print("-" * 56)
        for name, (C, A, I, reg) in res.items():
            print(f"{name:14s} {C + 0:8.4f} {A + 0:8.4f} {I + 0:8.4f}   {reg:10s}")
        return res
