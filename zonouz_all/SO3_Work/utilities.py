import numpy as np

def hat_map(v: np.ndarray) -> np.ndarray:
    """Convert a vector to its skew-symmetric matrix form."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

def vee_map(S: np.ndarray) -> np.ndarray:
    """Convert a skew-symmetric matrix back to a vector."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])