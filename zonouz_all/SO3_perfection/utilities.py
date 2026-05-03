import numpy as np


def hat_map(v):
    """Convert a vector to a skew-symmetric matrix."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

def vee_map(A):
    """Convert a skew-symmetric matrix to a vector."""
    return np.array([A[2, 1], A[0, 2], A[1, 0]])