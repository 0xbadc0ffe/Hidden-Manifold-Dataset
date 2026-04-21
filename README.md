# Hidden Manifold Dataset

Synthetic dataset generator for studying compositional retrieval and generalization in neural networks. Inspired by the **Hidden Manifold Model** introduced in:

> Goldt, S., Mézard, M., Krzakala, F., & Zdeborová, L. (2020). *Modelling the influence of data structure on learning in neural networks: the Hidden Manifold Model*. [arXiv:1909.11500](https://arxiv.org/abs/1909.11500)

---

## Model

Each observation is generated as:

```
x = A @ h + noise,   h = C @ F / sqrt(L)
```

- **F** ∈ ℝ^(dict_size × feature_dim) — shared feature dictionary (the hidden manifold basis)
- **C** ∈ ℝ^(num_patterns × dict_size) — sparse coefficient matrix (L non-zero entries per pattern)
- **h** ∈ ℝ^feature_dim — latent pattern (sparse linear combination of features)
- **A** ∈ ℝ^(obs_dim × feature_dim) — mixing matrix projecting to observation space
- **x** ∈ ℝ^obs_dim — observed input with additive Gaussian noise

Train and test sets can use different composition lengths (`L_train` vs `L_test`) to probe out-of-distribution generalization.

---

## Quickstart

```python
from src.hidden_manifold import HMD

data = HMD(
    num_patterns_train=100,   # distinct training patterns
    num_patterns_test=100,    # distinct test patterns
    dict_size=50,             # hidden manifold dimension (# dictionary features)
    feature_dim=128,          # dimensionality of each feature vector
    L_train=3,                # active features per training pattern
    L_test=5,                 # active features per test pattern (OOD if != L_train)
    obs_dim=128,              # observation dimensionality
    num_train=5,              # noisy samples per training pattern
    num_test=5,               # noisy samples per test pattern
    noise_std_train=0.1,
    noise_std_test=0.1,
    seed=42,
)

# Shapes
data["X_train"]          # (num_patterns_train * num_train,  obs_dim)
data["H_train"]          # (num_patterns_train * num_train,  feature_dim)  — latent patterns
data["C_train"]          # (num_patterns_train, dict_size)                  — sparse codes
data["pattern_ids_train"]# (num_patterns_train * num_train,)                — pattern index per sample
data["feature_dict"]     # (dict_size, feature_dim)                         — dictionary F
data["mixing_matrix"]    # (obs_dim, feature_dim)                           — matrix A
```

### Identity mixing (no projection)

Set `A="eye"` when you want observations to live directly in feature space (requires `obs_dim == feature_dim`):

```python
data = HMD(L_train=5, L_test=5, dict_size=15, A="eye")
```

### Reusing patterns across experiments

Pass pre-generated patterns via `rand_feats` to keep the latent structure fixed while varying other parameters:

```python
rand_feats = {
    "patterns_train": data["patterns_train"],
    "C_train":        data["C_train"],
    "patterns_test":  data["patterns_test"],
    "C_test":         data["C_test"],
}

data2 = HMD(noise_std_train=0.5, rand_feats=rand_feats)
```

---

## Output keys

| Key | Shape | Description |
|-----|-------|-------------|
| `X_train` / `X_test` | `(N*num_train, obs_dim)` | Observed inputs |
| `H_train` / `H_test` | `(N*num_train, feature_dim)` | Latent patterns (noiseless) |
| `C_train` / `C_test` | `(N, dict_size)` | Sparse composition coefficients |
| `pattern_ids_train` / `_test` | `(N*num_train,)` | Pattern index for each sample |
| `patterns_train` / `_test` | `(N, feature_dim)` | One representative per pattern |
| `feature_dict` | `(dict_size, feature_dim)` | Shared dictionary **F** |
| `mixing_matrix` | `(obs_dim, feature_dim)` | Mixing matrix **A** |
| `metadata` | dict | All scalar hyperparameters |

---

## Files

```
src/hidden_manifold.py   — dataset generator
playground.ipynb         — usage examples and visualizations
```
