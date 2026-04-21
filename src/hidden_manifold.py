"""Synthetic dataset generation for compositional retrieval experiments.

Generates data from a compositional model where each pattern is a sparse
linear combination of dictionary features, observed through a mixing matrix
with additive noise. Train and test sets can have different composition
lengths (L_train vs L_test) to study generalization.
"""

import numpy as np


def HMD(
    num_patterns_train=100,
    num_patterns_test=100,
    dict_size=50,
    feature_dim=128,
    L_train=3,
    L_test=5,
    obs_dim=128,
    num_train=5,
    num_test=5,
    noise_std_train=0.1,
    noise_std_test=0.1,
    seed=0,
    A=None,
    rand_feats=None,
):
    """Generate a compositional retrieval dataset with variable composition length.

    Each pattern h_i = C_i @ F where C_i is a sparse coefficient vector
    (L active entries) and F is a shared feature dictionary. Observations
    are x = A @ h + noise.

    Args:
        num_patterns_train: Number of distinct training patterns.
        num_patterns_test: Number of distinct test patterns.
        dict_size: Number of features in the dictionary (latent manifold dimension).
        feature_dim: Dimensionality of each feature vector.
        L_train: Number of active dictionary features per training pattern.
        L_test: Number of active dictionary features per test pattern.
        obs_dim: Observation dimensionality (after mixing matrix A).
        num_train: Number of noisy samples per training pattern.
        num_test: Number of noisy samples per test pattern.
        noise_std_train: Standard deviation of training observation noise.
        noise_std_test: Standard deviation of test observation noise.
        seed: Random seed for reproducibility.
        A: Mixing matrix (obs_dim x feature_dim). Random Gaussian if None.
        rand_feats: Pre-generated features dict (optional).

    Returns:
        Dictionary with keys:
            X_train, H_train, C_train, pattern_ids_train,
            X_test, H_test, C_test, pattern_ids_test,
            patterns_train, patterns_test, feature_dict, mixing_matrix,
            metadata.
    """
    np.random.seed(seed)

    # 1. Shared feature dictionary: F ∈ ℝ^{dict_size x feature_dim}
    feature_dict = np.random.randn(dict_size, feature_dim)

    # 2. Mixing matrix: A ∈ ℝ^{obs_dim x feature_dim}
    if A is None:
        A = np.random.randn(obs_dim, feature_dim)
    elif A == "eye":
        assert obs_dim == feature_dim, "For A='eye', obs_dim must equal feature_dim"
        A = np.eye(obs_dim, feature_dim)

    def generate_patterns(num_patterns, L):
        C = np.zeros((num_patterns, dict_size))
        for i in range(num_patterns):
            active = np.random.choice(dict_size, size=min(dict_size, L), replace=False)
            C[i, active] = np.random.uniform(-1.0, 1.0, size=min(dict_size, L))
        patterns = C @ feature_dict / L**0.5  # Normalize by L for consistent scale
        return patterns, C

    def make_noisy_observations(patterns, num_samples_per_pattern, noise_std):
        X, Xi, P = [], [], []
        for i, pattern in enumerate(patterns):
            for _ in range(num_samples_per_pattern):
                noise = np.random.normal(0, noise_std, size=obs_dim)
                x = A @ pattern + noise
                X.append(x)
                Xi.append(pattern)
                P.append(i)
        return np.stack(X), np.stack(Xi), np.array(P)

    if rand_feats is not None:
        # Use provided random features for train and test
        patterns_train = rand_feats['patterns_train']
        C_train =  rand_feats['C_train']
        X_train, H_train, pattern_ids_train = make_noisy_observations(
            patterns_train, num_train, noise_std_train
        )
    
        patterns_test = rand_feats['patterns_test']
        C_test =  rand_feats['C_test']
        X_test, H_test, pattern_ids_test = make_noisy_observations(
            patterns_test, num_test, noise_std_test
        )
    else:
        # 3. Generate train patterns (L_train)
        patterns_train, C_train = generate_patterns(num_patterns_train, L_train)
        X_train, H_train, pattern_ids_train = make_noisy_observations(
            patterns_train, num_train, noise_std_train
        )

        # 4. Generate test patterns (L_test)
        patterns_test, C_test = generate_patterns(num_patterns_test, L_test)
        X_test, H_test, pattern_ids_test = make_noisy_observations(
            patterns_test, num_test, noise_std_test
        )

    return {
        "X_train": X_train,
        "H_train": H_train,
        "C_train": C_train,
        "pattern_ids_train": pattern_ids_train,

        "X_test": X_test,
        "H_test": H_test,
        "C_test": C_test,
        "pattern_ids_test": pattern_ids_test,

        "patterns_train": patterns_train,
        "patterns_test": patterns_test,
        "feature_dict": feature_dict,
        "mixing_matrix": A,

        "metadata": {
            "dict_size": dict_size,
            "feature_dim": feature_dim,
            "obs_dim": obs_dim,
            "L_train": L_train,
            "L_test": L_test,
            "noise_std_train": noise_std_train,
            "noise_std_test": noise_std_test
        }
    }
