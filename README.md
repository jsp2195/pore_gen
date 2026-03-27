# poregen: Geometry-First Autoregressive Generative Modeling for Porous Media

`poregen` is a complete runnable reference implementation of a **geometry-first, physically constrained, autoregressive** pore-network generator for porous media.

## Mathematical Object

Each sample is a pore network graph:

\[
G = (V, E, V_w, E_w)
\]

- `V`: pores (nodes)
- `E`: throats (edges)
- `V_w`: node attributes `(x, y, z, pore_radius)`
- `E_w`: edge attributes `(throat_radius, throat_length)`

Data tensors:
- `X_nodes`: `(N, 4)`
- `edge_index`: `(2, M)` with `i < j`
- `X_edges`: `(M, 2)`

with metadata:
- `domain_size`
- `porosity`
- `spanning_x / spanning_y / spanning_z`

## Core Design Choices

### 1) Geometry-first generation
For node `i`, model samples `(x_i, y_i, z_i, r_i)` first. Edge candidates are only formed to previous nodes `j < i` that are geometrically feasible under distance cutoff.

### 2) Hierarchical edge model
Implemented hierarchy:
- `p(edge_ij | x_i, r_i, x_j, r_j, d_ij)`
- `p(throat_radius_ij | edge_ij, x_i, r_i, x_j, r_j, d_ij)`

`throat_length` is deterministically computed from geometry:
- `throat_length = max(d_ij - 0.5 * (r_i + r_j), eps)`

### 3) Physical constraints by parameterization
- `throat_radius = sigmoid(f_ij) * min(r_i, r_j)` ⇒ always satisfies
  `throat_radius <= min(pore_radius_i, pore_radius_j)`.
- `throat_length` is geometry-derived and therefore strongly constrained by distance.
- No clipping or rejection postprocessing is used.

### 4) Strict autoregressive causality
Node `i` depends only on summary of nodes `{0..i-1}`. Edges for `i` only connect to previous nodes. Sampling follows this exact sequence.

### 5) Connectivity awareness
- Construction rule: each node `i>0` always gets at least one edge to previous nodes (argmax-probability fallback when Bernoulli draws are empty).
- Training loss includes connectivity encouragement penalty.
- Spanning awareness included via spanning loss term.

### 6) Transport relevance
The representation supports direct reconstruction to OpenPNM-like arrays and evaluation includes porosity, permeability proxy, and formation-factor proxy.

## Package Layout

- `poregen/data.py`: graph object + I/O
- `poregen/synthetic.py`: synthetic fallback dataset
- `poregen/model.py`: sequential generator + training losses + sampling
- `poregen/physics.py`: porosity/permeability/formation-factor proxies
- `poregen/topology.py`: degree, components, spanning
- `poregen/reconstruct.py`: OpenPNM-like reconstruction export
- `poregen/eval.py`: geometry/topology/physics evaluation and comparison
- `poregen/cli.py`: CLI (`preprocess`, `extract`, `train`, `sample`, `reconstruct`, `evaluate`)

## Installation

```bash
python -m pip install -e .
```

## End-to-End Example Run

```bash
# 1) Prepare "real" (synthetic fallback) training data
poregen preprocess --out artifacts/data_real.json --n-graphs 48 --seed 7

# 2) Train autoregressive geometry-first model
poregen train --data artifacts/data_real.json --model-out artifacts/model.json --log-out artifacts/train_logs.json --epochs 80 --seed 7

# 3) Sample generated pore networks
poregen sample --model artifacts/model.json --out artifacts/data_gen.json --n-samples 24 --seed 11

# 4) Reconstruct generated samples to OpenPNM-like JSON
poregen reconstruct --input artifacts/data_gen.json --out-dir artifacts/reconstructed

# 5) Evaluate generated vs real
poregen evaluate --real artifacts/data_real.json --generated artifacts/data_gen.json --out artifacts/eval_report.json
```

## Implemented Training Objectives

For each graph minibatch (full-batch in this minimal reference):

- **Node loss**: Gaussian NLL on `(x, y, z, r)`.
- **Edge existence loss**: BCE on candidate edges.
- **Throat radius loss**: regression MSE on positive edges.
- **Constraint penalty**: `relu(r_t - min(r_i, r_j))^2`.
- **Geometry overlap penalty**: `relu(r_i + r_j - d_ij)^2`.
- **Topology connectivity penalty**: `relu(1 - sum_j p(edge_ij))^2`.
- **Spanning penalty**: consistency with graph spanning flag.
- **Physics penalty**: porosity consistency.

## Determinism

All pipeline stages expose `--seed` and use deterministic Python RNG instances (`random.Random(seed)`).

## Notes

- This repository intentionally provides a complete, lightweight research scaffold with strict physics-aware parameterization and causal generation.
- For large-scale studies, this code can be extended with richer feature encoders, batching, and external simulation engines (e.g. OpenPNM solvers).
