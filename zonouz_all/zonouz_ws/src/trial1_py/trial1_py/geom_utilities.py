import numpy as np
from math import sin, cos, pi, sqrt
from numpy.linalg import inv
from scipy.spatial.transform import Rotation as R
# from CONSTANTS_SIM import GRAVITY as G, MASS, J
from trial1_py.CONSTANTS_SIM import GRAVITY as G, MASS, J
# Define control gains
KX: float = 16.0
KV: float = 16.0
KR: float = 8.81
KOM: float = 2.54



def get_reference(t: float = 0.0, ref_type: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    if ref_type == 0: # Hover reference
        x_des = np.array([0, 0, -3])
        x_d_des = np.array([0, 0, 0])
        x_2d_des = np.array([0, 0, 0])
        x_3d_des = np.array([0, 0, 0])
        x_4d_des = np.array([0, 0, 0])
        b1_dir = np.array([1, 0, 0])
        b1_dir_dot = np.array([0, 0, 0])
        b1_dir_ddot = np.array([0, 0, 0])

        return x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot

    elif ref_type == 1: # Gorbani reference
        x_des = np.array([0.4*t, 0.4*np.sin(pi*t), 0.6*np.cos(pi*t)])
        x_d_des = np.array([0.4, 0.4*pi*np.cos(pi*t), -0.6*pi*np.sin(pi*t)])
        x_2d_des = np.array([0, -0.4*pi**2*np.sin(pi*t), -0.6*pi**2*np.cos(pi*t)])
        x_3d_des = np.array([0, -0.4*(pi**3)*np.cos(pi*t), 0.6*(pi**3)*np.sin(pi*t)])
        x_4d_des = np.array([0, 0.4*(pi**4)*np.sin(pi*t), 0.6*(pi**4)*np.cos(pi*t)])
        b1_dir = np.array([np.cos(pi*t), np.sin(pi*t), 0])
        b1_dir_dot = pi * np.array([-np.sin(pi*t), np.cos(pi*t), 0])
        b1_dir_ddot = (pi**2) * np.array([-np.cos(pi*t), -np.sin(pi*t), 0])
        return x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot
    
    elif ref_type == 2: # Circle Path on XY at Z = -3 and No Yaw
        T_orbit: float = 10.0  # seconds
        w_orbit: float = 2 * pi / T_orbit  # rad/s
        x_des = np.array([3 * cos(w_orbit * t), 3 * sin(w_orbit * t), -3])
        x_d_des = np.array([-3 * w_orbit * sin(w_orbit * t), 3 * w_orbit * cos(w_orbit * t), 0])
        x_2d_des = np.array([-3 * (w_orbit**2) * cos(w_orbit * t), -3 * (w_orbit**2) * sin(w_orbit * t), 0])
        x_3d_des = np.array([3 * (w_orbit**3) * sin(w_orbit * t), -3 * (w_orbit**3) * cos(w_orbit * t), 0])
        x_4d_des = np.array([3 * (w_orbit**4) * cos(w_orbit * t), 3 * (w_orbit**4) * sin(w_orbit * t), 0])
        b1_dir = np.array([1.0, 0.0, 0.0])
        b1_dir_dot = np.array([0.0, 0.0, 0.0])
        b1_dir_ddot = np.array([0.0, 0.0, 0.0])
        return x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot

    elif ref_type == 3:  # Circle Path on XY with Z oscillating from -1 to -5 cosine and no yaw
        T_orbit: float = 10.0
        w_orbit: float = 2 * pi / T_orbit  # rad/s
        x_des = np.array([3 * cos(w_orbit * t), 3 * sin(w_orbit * t), 2 * cos(w_orbit * t) - 3])
        x_d_des = np.array([-3 * w_orbit * sin(w_orbit * t), 3 * w_orbit * cos(w_orbit * t), -2 * w_orbit * sin(w_orbit * t)])
        x_2d_des = np.array([-3 * (w_orbit**2) * cos(w_orbit * t), -3 * (w_orbit**2) * sin(w_orbit * t), 2 * (w_orbit**2) * cos(w_orbit * t)])
        x_3d_des = np.array([3 * (w_orbit**3) * sin(w_orbit * t), -3 * (w_orbit**3) * cos(w_orbit * t), -2 * (w_orbit**3) * sin(w_orbit * t)])
        x_4d_des = np.array([3 * (w_orbit**4) * cos(w_orbit * t), 3 * (w_orbit**4) * sin(w_orbit * t), 2 * (w_orbit**4) * cos(w_orbit * t)])
        b1_dir = np.array([1.0, 0.0, 0.0])
        b1_dir_dot = np.array([0.0, 0.0, 0.0])
        b1_dir_ddot = np.array([0.0, 0.0, 0.0])
        return x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot
    
    elif ref_type == 4:  # Circle Path on XY with Z oscillating from -1 to -5 cosine and with yaw revolutions with period of 30 sec
        T_orbit: float = 10.0
        w_orbit: float = 2 * pi / T_orbit  # rad/s
        x_des = np.array([3 * cos(w_orbit * t), 3 * sin(w_orbit * t), 2 * cos(w_orbit * t) - 3])
        x_d_des = np.array([-3 * w_orbit * sin(w_orbit * t), 3 * w_orbit * cos(w_orbit * t), -2 * w_orbit * sin(w_orbit * t)])
        x_2d_des = np.array([-3 * (w_orbit**2) * cos(w_orbit * t), -3 * (w_orbit**2) * sin(w_orbit * t), 2 * (w_orbit**2) * cos(w_orbit * t)])
        x_3d_des = np.array([3 * (w_orbit**3) * sin(w_orbit * t), -3 * (w_orbit**3) * cos(w_orbit * t), -2 * (w_orbit**3) * sin(w_orbit * t)])
        x_4d_des = np.array([3 * (w_orbit**4) * cos(w_orbit * t), 3 * (w_orbit**4) * sin(w_orbit * t), 2 * (w_orbit**4) * cos(w_orbit * t)])

        # Yaw revolutions with period of 30 seconds
        T_rev: float = 30.0  # seconds
        w_rev = 2 * pi / T_rev
        b1_dir = np.array([cos(w_rev * t), sin(w_rev * t), 0])
        b1_dir_dot = w_rev * np.array([-sin(w_rev * t), cos(w_rev * t), 0])
        b1_dir_ddot = (w_rev**2) * np.array([-cos(w_rev * t), -sin(w_rev * t), 0])
        return x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot


    else:
        raise ValueError("Invalid reference type")


def deriv_vect(a, a_d, a_dd):
    a_norm = np.linalg.norm(a)
    b = a / a_norm
    b_dot = a_d / a_norm - a * np.inner(a, a_d) / a_norm**3
    b_ddot = a_dd / a_norm - a_d / (a_norm**3) * (2 * np.inner(a, a_d)) - a / (a_norm**3) *(np.inner(a_d, a_d) + np.inner(a, a_dd)) + 3 * a / (a_norm**5) * (np.inner(a, a_d)**2)

    return b, b_dot, b_ddot

def hat_map(x):
    output = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return output

def vee_map(x):
    output = np.array([x[2,1], x[0,2], x[1,0]])
    return output

def err_Om(R, R_d, Om, Om_d):
    prod1 = np.dot(np.transpose(R),R_d)
    output = Om - np.dot(prod1,Om_d)
    return output


def lee_geom_cont(z: np.ndarray, ref: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot = ref

    x = np.array([z[0], z[1], z[2]])
    v = np.array([z[3], z[4], z[5]])
    R = np.reshape(z[6:15],(3,3))
    Om = np.array([z[15], z[16],z[17]])

    e3 = np.array([0, 0, 1])
    Om_hat = hat_map(Om)
    b3 = np.dot(R,e3)
    b3_dot = np.linalg.multi_dot([R, Om_hat, e3])

    print(f"{b3=}")

    ex = x - x_des
    ev = v - x_d_des
    f_vect = - KX*ex - KV*ev + MASS*G*e3 + MASS * x_2d_des
    print(f"{f_vect =}")
    f =  np.inner(f_vect, b3)
    print(f"{f =}")
    ev_dot = - G * e3 + f / MASS * b3 - x_2d_des
    f_vect_dot = - KX * ev - KV * ev_dot + MASS * x_3d_des
    f_dot = np.inner(f_vect_dot, b3) + np.inner(f_vect, b3_dot)
    ev_ddot = f_dot / MASS * b3 + f / MASS * b3_dot - x_3d_des
    f_vect_ddot = - KX * ev_dot - KV * ev_ddot + MASS * x_4d_des

    b3_des, b3_des_dot, b3_des_ddot = deriv_vect(f_vect, f_vect_dot, f_vect_ddot)

    A2 = - np.cross(b1_dir, b3_des)
    A2_dot = - np.cross((b1_dir_dot), b3_des) - np.cross((b1_dir), b3_des_dot)
    A2_ddot = - np.cross((b1_dir_ddot), b3_des) - 2 * np.cross((b1_dir_dot), b3_des_dot) - np.cross((b1_dir), b3_des_ddot)

    b2_des, b2_des_dot, b2_des_ddot = deriv_vect(A2, A2_dot, A2_ddot)

    b1_des = np.cross(b2_des, b3_des)
    b1_des_dot = np.cross(b2_des_dot, b3_des) + np.cross(b2_des, b3_des_dot)
    b1_des_ddot = np.cross(b2_des_ddot, b3_des) + 2 * np.cross(b2_des_dot, b3_des_dot) + np.cross(b2_des, b3_des_ddot)

    R_des = np.array([b1_des, b2_des, b3_des]).T
    R_des_d = np.array([b1_des_dot, b2_des_dot, b3_des_dot]).T
    R_des_ddot = np.array([b1_des_ddot, b2_des_ddot, b3_des_ddot]).T

    Om_des = vee_map(np.dot(np.transpose(R_des),R_des_d))
    Om_des_d = vee_map(np.dot(np.transpose(R_des),R_des_ddot) - np.dot(hat_map(Om_des), hat_map(Om_des)))

    e_R = 0.5 * vee_map(np.dot(np.transpose(R_des),R) - np.dot(np.transpose(R),R_des))
    e_Om = err_Om(R, R_des, Om, Om_des)
    
    M = -KR * e_R - KOM * e_Om - np.linalg.multi_dot([J, Om_hat, np.transpose(R), R_des, Om_des]) + np.linalg.multi_dot([J, np.transpose(R), R_des, Om_des_d])

    return M, f, R_des