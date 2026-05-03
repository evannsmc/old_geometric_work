import numpy as np

GRAVITY: float = 9.806  # (m/s^2) gravitational acceleration
MASS: float = 2.0  # (kg) mass of the quadrotor in sim
INERTIA: np.ndarray = np.diag([0.02166667, 0.02166667, 0.04])  # (kg*m^2)
C_TAU: float = 0.016 # moment constant
J: np.ndarray = np.array([  # Inertia matrix for the quadrotor
    [0.02166667, 0, 0],
    [0, 0.02166667, 0],
    [0, 0, 0.04]
    ])  # (kg*m^2) inertia matrix


MOTOR_POS: np.ndarray = np.array([  # Rotor layout in meters
    [ 0.174, 0.174],  # Rotor 0
    [-0.174,  0.174],  # Rotor 1
    [ -0.174,  -0.174],  # Rotor 2
    [-0.174, -0.174],  # Rotor 3
])
MOTOR_DIST: float = float(np.linalg.norm(MOTOR_POS[0]))  # Distance from center to rotor

forces2fM_matrix = np.array([
    [1, 1, 1, 1],
    [0, -MOTOR_DIST, 0, MOTOR_DIST],
    [MOTOR_DIST, 0, -MOTOR_DIST, 0],
    [-C_TAU, C_TAU, -C_TAU, C_TAU]
])
fM2forces_matrix = np.linalg.inv(forces2fM_matrix)  # inverse of the forces to input matrix

YAW_DIR: np.ndarray = np.array([+1, +1, -1, -1])  # CCW (+) / CW (–)

