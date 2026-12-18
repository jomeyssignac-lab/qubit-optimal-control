# Optimal Control of a Qubit: From Ideal Dynamics to a Lossy Cavity

A cleaned-up, runnable summary of my bachelor thesis at the **RIKEN Center for Quantum Computing** (Jan–Mar 2026), supervised by Dr Neill Lambert and Dr Paul Menczel.

**Question:** how well can we steer a qubit to a target state with a shaped control pulse, as the model becomes more realistic?

Open the notebook directly on GitHub to see all results and figures: [`qubit_optimal_control.ipynb`](qubit_optimal_control.ipynb).

## What's inside

| Part | System | Method | Result |
| --- | --- | --- | --- |
| 1 | Ideal qubit, lab frame | Custom gradient-based optimisation in JAX (`lax.scan`, autodiff) + SciPy BFGS | Fidelity 0.99997 |
| 2 | Ideal qubit, rotating frame | `qutip-qoc` with the JOPT algorithm | Fidelity > 0.99999 |
| 3 | Qubit with energy relaxation (T1) | Lindblad superoperator in JAX; pulse shape **and** gate duration optimised | Fidelity 0.9997 |
| 3b | Same, generic target (θ = π/3, φ = π/4) | Multi-start optimisation; both controls used in the ratio predicted by geometry | Fidelity 0.9999 |
| 4 | Qubit coupled to a lossy cavity | `qutip-qoc` JOPT on the Liouvillian | State fidelity 0.87 (0.99 without cavity loss) |

Every optimised pulse is re-simulated independently with QuTiP's `mesolve`. This check showed that, for open systems, JOPT's default objective is a trace-distance cost rather than the state fidelity, so both are reported in Part 4.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook qubit_optimal_control.ipynb
```

The whole notebook runs in under a minute on a laptop CPU.

## Built with

Python · JAX · SciPy · QuTiP · qutip-qoc · Matplotlib
