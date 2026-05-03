from jax import numpy as jnp
from jax import jit, jacfwd, lax, jacrev, hessian
from jax import debug
from .CONSTANTS_SIM import *

ALPHA_SPEEDUP: jnp.ndarray = jnp.array([20, 30, 30, 30]).reshape((4,1)) # Speed-up parameter for control input change

def hat_map(x):
    output = jnp.array([[jnp.array([0.]), -x[2], x[1]], [x[2], jnp.array([0.]), -x[0]], [-x[1], x[0], jnp.array([0.])]])
    return output

# @jit
def dynamics(state: jnp.ndarray, input: jnp.ndarray) -> jnp.ndarray:
    
    x = state[0:3]  # Position
    v = state[3:6]  # Velocity
    R = jnp.reshape(state[6:15], (3, 3))  # Rotation matrix
    Om = state[15:18]  # Angular velocity

    f = input[0]  # Total thrust
    M = input[1:4]  # Moment vector [Mx, My, Mz]
    m = MASS  # Mass of the quadrotor

    e3 = jnp.array([0, 0, 1])
    Om_hat = hat_map(Om)
    b3 = jnp.dot(R,e3)
    J_inv = jnp.linalg.pinv(INERTIA)
    
    dxdt = v
    dvdt = - GRAVITY * e3 + f * b3 / m
    dRdt = jnp.dot(R, Om_hat)
    dOmdt = jnp.dot(J_inv, M)
    dzdt = jnp.vstack((dxdt.reshape(-1,1), dvdt.reshape(-1,1), dRdt.reshape(-1,1), dOmdt.reshape(-1,1)))

    
    return dzdt

# @jit
def fwd_euler(state, input, lookahead_step, integrations_int):
    """Forward Euler integration."""
    def for_function(i, current_state):
        return current_state + dynamics(current_state, input) * lookahead_step

    pred_state = lax.fori_loop(0, integrations_int, for_function, state)
    return pred_state

# @jit
def predict_state(state, u, T_lookahead, lookahead_step):
    """Predict the next state at time t+T via fwd euler integration of nonlinear dynamics."""
    # integrations_int = (T_lookahead / lookahead_step).astype(int)
    integrations_int = int(T_lookahead / lookahead_step)
    pred_state = fwd_euler(state, u, lookahead_step, integrations_int)
    return pred_state

# @jit
def predict_output(state, u, T_lookahead, lookahead_step):
    """Take output from the predicted states."""
    pred_state = predict_state(state, u, T_lookahead, lookahead_step)
    # TODO: take the predticed state, which is a 18x1 vector, and return the output as a 4x1 vector by getting the yaw radian from the rotation matrix inside the state vector
    rotation_matrix = jnp.reshape(pred_state[6:15], (3, 3))  # Extract rotation matrix from the predicted state
    yaw = jnp.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])  # Calculate yaw from the rotation matrix
    pred_output= jnp.vstack((pred_state[0:3], yaw.reshape(-1, 1)))  # Combine position and yaw into a single output vector
    return pred_output

# @jit
def get_jac_pred_u(state, last_input, T_lookahead, lookahead_step):
    """Get the jacobian of the predicted output with respect to the control input."""
    raw_val = jacfwd(predict_output, 1)(state, last_input, T_lookahead, lookahead_step)
    return raw_val.reshape((4,4))

# @jit
def get_inv_jac_pred_u(state, last_input, T_lookahead, lookahead_step):
    """Get the inverse of the jacobian of the predicted output with respect to the control input."""
    return jnp.linalg.pinv(get_jac_pred_u(state, last_input, T_lookahead, lookahead_step).reshape((4,4)))

# @jit
def nr_controller(currstate, currinput, ref, T_lookahead, lookahead_step, integration_step):
    """Standard Newton-Raphson method to track the reference trajectory with forward euler integration of dynamics for prediction."""
    pred = predict_output(currstate, currinput, T_lookahead, lookahead_step)
    print("pred: ", pred)
    print("ref: ", ref)
    debug.print(f"pred: {pred}")
    debug.print(f"ref: {ref}")
    error = get_tracking_error(ref, pred) # calculates tracking error
    print("error: ", error)
    debug.print(f"error: {error}")
    dgdu = get_jac_pred_u(currstate, currinput, T_lookahead, lookahead_step)
    dgdu_inv = jnp.linalg.inv(dgdu)
    print("dgdu: ", dgdu)
    debug.print(f"dgdu: {dgdu}")
    print("dgdu_inv: ", dgdu_inv)
    debug.print(f"dgdu_inv: {dgdu_inv}")

    udot = dgdu_inv @ error # calculates newton-raphson control input without speed-up parameter    
    print("udot: ", udot)
    debug.print(f"udot: {udot}")
    change_u = udot * integration_step #crude integration of udot to get u (maybe just use 0.02 as period)
    alpha_change_u = ALPHA_SPEEDUP * change_u # speed-up parameter to improve stability and speed up convergence
    u = currinput + alpha_change_u  # apply the change to the current input
    
    print("u: ", u)
    debug.print(f"u: {u}")
    return u


# @jit
def get_tracking_error(ref, pred):
    """Calculates the tracking error between the reference and predicted outputs with yaw error handled by quaternions."""
    err = ref - pred
    err = err.at[3, 0].set(shortest_path_yaw_quaternion(pred[3, 0], ref[3, 0]))
    return err

# @jit
def quaternion_from_yaw(yaw):
    """Converts a yaw angle to a quaternion."""
    half_yaw = yaw / 2.0
    return jnp.array([jnp.cos(half_yaw), 0, 0, jnp.sin(half_yaw)])

# @jit
def quaternion_conjugate(q):
    """Returns the conjugate of a quaternion."""
    return jnp.array([q[0], -q[1], -q[2], -q[3]])

# @jit
def quaternion_multiply(q1, q2):
    """Multiplies two quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return jnp.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

# @jit
def yaw_error_from_quaternion(q):
    """Returns the yaw error from the quaternion of angular error."""
    return 2 * jnp.arctan2(q[3], q[0])

# @jit
def quaternion_normalize(q):
    """Normalizes a quaternion."""
    return q / jnp.linalg.norm(q)

# @jit
def shortest_path_yaw_quaternion(current_yaw, desired_yaw):
    """Returns the shortest path between two yaw angles with quaternions."""
    q_current = quaternion_normalize(quaternion_from_yaw(current_yaw))
    q_desired = quaternion_normalize(quaternion_from_yaw(desired_yaw))
    q_error = quaternion_multiply(q_desired, quaternion_conjugate(q_current))
    q_error_normalized = quaternion_normalize(q_error)
    return yaw_error_from_quaternion(q_error_normalized)
