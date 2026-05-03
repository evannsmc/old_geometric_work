from jax import numpy as jnp

def hat_map(v: jnp.ndarray) -> jnp.ndarray:
    """Convert a vector to its skew-symmetric matrix form."""
    return jnp.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

def vee_map(S: jnp.ndarray) -> jnp.ndarray:
    """Convert a skew-symmetric matrix back to a vector."""
    return jnp.array([S[2, 1], S[0, 2], S[1, 0]])