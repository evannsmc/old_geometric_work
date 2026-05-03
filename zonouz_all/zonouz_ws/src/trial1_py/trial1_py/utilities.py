import math as m
import numpy as np  
from rosidl_parser.definition import BasicType
from rosidl_parser.definition import Array
from .CONSTANTS_SIM import MASS, GRAVITY

"""The following set of constants and functions are useful for all scripts/modules in this package

#TODO: Elaborate more on what is defined here and where they're likely to be used.

"""

def get_throttle_command_from_force(self, collective_thrust, sim): #Converts force to throttle command
    """ Convert the positive collective thrust force to a positive throttle command. """
    print(f"Conv2Throttle: collective_thrust: {collective_thrust}")
    if sim:
        motor_speed = m.sqrt(collective_thrust / (4.0 * self.MOTOR_CONSTANT))
        throttle_command = (motor_speed - self.MOTOR_VELOCITY_ARMED) / self.MOTOR_INPUT_SCALING
        print(f"conv2throttle: thrust: {throttle_command = }")
        return throttle_command
    
    if not sim:
        a = 0.00705385408507030
        b = 0.0807474474438391
        c = 0.0252575818743285

        # equation form is a*x + b*sqrt(x) + c = y
        throttle_command = a*collective_thrust + b*m.sqrt(collective_thrust) + c
        print(f"conv2throttle: thrust: {throttle_command = }")
        return throttle_command

def get_force_from_throttle_command(self, throttle_command, sim): #Converts throttle command to force
    """ Convert the positive throttle command to a positive collective thrust force. """
    print(f"Conv2Force: throttle_command: {throttle_command}")
    if sim:
        motor_speed = (throttle_command * self.MOTOR_INPUT_SCALING) + self.MOTOR_VELOCITY_ARMED
        collective_thrust = 4.0 * self.MOTOR_CONSTANT * motor_speed ** 2
        print(f"conv2force: force: {collective_thrust = }")
        return collective_thrust
    
    if not sim:
        a = 19.2463167420814
        b = 41.8467162352942
        c = -7.19353022443441

        # equation form is a*x^2 + b*x + c = y
        collective_thrust = a*throttle_command**2 + b*throttle_command + c
        print(f"conv2force: force: {collective_thrust = }")
        return collective_thrust

def motor_thrusts_from_force_and_moments(f: np.ndarray, M: np.ndarray, MOTOR_DIST: float, C_TAU: float) -> np.ndarray:
    """
    Compute individual motor thrusts from total thrust and moments.

    Args:
        f (float): total thrust
        M (np.ndarray): moment vector [Mx, My, Mz]
        d (float): distance from center to rotor
        c_f (float): torque-to-thrust coefficient

    Returns:
        np.ndarray: motor thrusts [f1, f2, f3, f4]
    """
    d = MOTOR_DIST
    c_f = C_TAU
    A = np.array([
        [1, 1, 1, 1],
        [0, -d, 0, d],
        [d, 0, -d, 0],
        [-c_f, c_f, -c_f, c_f]
    ])
    fM = np.vstack((f, M))
    #print(f"{fM=}")
    # motor_forces = np.linalg.inv(A) @ fM
    # print(f"{motor_forces=}")
    motor_forces = np.clip(np.linalg.solve(A, fM), 0., MASS * GRAVITY + 3)
    # print(f"{motor_forces=}")
    # exit(0)
    return motor_forces



# ~~ The following functions handle quaternion operations ~~
def euler_from_quaternion(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
        """ Convert a quaternion [w,x,y,z] into euler angles (roll, pitch, yaw).


        roll is rotation around x in radians (counterclockwise)
        pitch is rotation around y in radians (counterclockwise)
        yaw is rotation around z in radians (counterclockwise)

        Args:
            w (float): The scalar part of the quaternion.
            x (float): The x component of the quaternion.
            y (float): The y component of the quaternion.
            z (float): The z component of the quaternion.

        Returns:
            tuple: A tuple containing the roll, pitch, and yaw angles in radians.

        Raises:
            ValueError: If the inputs are not numeric values.

        Note:
            Based on the conversion formula:
            roll_x = atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            pitch_y = asin(2.0 * (w * y - z * x))
            yaw_z = atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        """

        # if not (isinstance(w, (int, float)) and isinstance(x, (int, float)) and
        #         isinstance(y, (int, float)) and isinstance(z, (int, float))):
        #     raise ValueError("Input quaternion must be four numeric values: [w, x, y, z].")
        for name, val in zip(("w","x","y","z"), (w, x, y, z)):
            if not isinstance(val, (int, float)):
                raise TypeError(
                                f"\n{'=' * 60}"
                                f"\nInvalid input type for {name}\n"
                                f"Expected int or float\n"
                                f"Received {type(val).__name__}\n"
                                f"{'=' * 60}"
                                )
        

        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = m.atan2(t0, t1)
    
        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = m.asin(t2)
    
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = m.atan2(t3, t4)
    
        return roll_x, pitch_y, yaw_z # in radians

def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    """ Return the conjugate of a quaternion.
    
    The conjugate of a quaternion q = [w, x, y, z] is defined as:
        q* = [w, -x, -y, -z]
        where w is the scalar part and (x, y, z) are the vector part of the quaternion.
    This is useful for various quaternion operations, such as finding the distance between two quaternions or performing quaternion division.

    Args:
        q (np.ndarray): The quaternion to conjugate, expected to be a 1D array of shape (4,).
    Returns:
        np.ndarray: The conjugate of the quaternion, a 1D array of shape (4,).

    Raises:
        ValueError: If the input quaternion does not have exactly 4 elements.
    """

    if q.shape != (4,):
        raise ValueError("Input quaternion must be a 1D array with 4 elements.")
    
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quaternion_multiply(q1, q2):
    """ Multiply two quaternions.
    
    The multiplication of two quaternions q1 = [w1, x1, y1, z1] and q2 = [w2, x2, y2, z2] is defined as:
        q1 * q2 = [
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ]
        where w is the scalar part and (x, y, z) are the vector part of the quaternion.

    This is useful for combining rotations represented by quaternions.

    Args:
        q1 (np.ndarray): The first quaternion, expected to be a 1D array of shape (4,).
        q2 (np.ndarray): The second quaternion, expected to be a 1D array of shape (4,).
    Returns:
        np.ndarray: The product of the two quaternions, a 1D array of shape (4,).
    Raises:
        ValueError: If either input quaternion does not have exactly 4 elements.
    
    """
    if q1.shape != (4,) or q2.shape != (4,):
        raise ValueError("Both input quaternions must be 1D arrays with 4 elements.")
    
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def quaternion_shortest_path(q: np.ndarray) -> np.ndarray:
    """ Calculate the shortest path quaternion. 

    This function ensures that the quaternion represents the shortest rotation path. 
    Rotations represented by quaternions can have two representations (q and -q).
    For example, a rotation of 180 degrees can be represented by both (0, 0, 1, 0) and (0, 0, -1, 0).
    
    Similarly, a rotation from 0degrees to 20deg can be represented by turning CW 20 degrees or CCW 340 degrees.
    The first way is the short path, and the other is the long path.

    In quaternion representation, the shortest path (20deg CW) is the one with a positive scalar part (w).
    Therefore, we take the sign of the scalar part (w) of the quaternion and multiply the quaternion by it.
    So, if the scalar part is negative, we multiply the quaternion by -1 to ensure the shortest path is represented.
    And if the scalar part is positive, we leave the quaternion unchanged by multiplying it by +1.

    Args:
        q (np.ndarray): The quaternion to process, expected to be a 1D array of shape (4,).
        
    Returns:
        np.ndarray: The quaternion representing the shortest path.

    Raises:
        ValueError: If the input quaternion does not have exactly 4 elements.
    
    """
    if q.shape != (4,):
        raise ValueError("Input quaternion must be a 1D array with 4 elements.")
    return np.sign(q[0]) * q

def quaternion_normalize(q: np.ndarray) -> np.ndarray:
    """ Normalize a quaternion.

    This ensures the quaternion has a unit norm.

    Args:
        q (np.ndarray): The quaternion to normalize, expected to be a 1D array of shape (4,).

    Returns:
        np.ndarray: The normalized quaternion.

    Raises:
        ValueError: If the input quaternion does not have exactly 4 elements. 
    """

    if q.shape != (4,):
        raise ValueError("Input quaternion must be a 1D array with 4 elements.")
    
    return q / np.linalg.norm(q)

def yaw_radians_from_pure_yaw_quaternion(q: np.ndarray) -> float:
    """ Extract the yaw error (in radians) from a quaternion.
    
        1. The quaternion is in the form [w, 0, 0, z], where w = cos(yaw/2) and z = sin(yaw/2).
        2. The yaw angle can be calculated as: yaw = 2 * atan2(z, w).
        3. This gives us the yaw angle in radians.
        
    Args:
        q (np.ndarray): The quaternion representing a pure yaw rotation, expected to be a 1D array of shape (4,).

    Returns:
        float: The yaw angle in radians.
    
    Raises:
        ValueError: If the input quaternion does not have exactly 4 elements.
    """

    if q.shape != (4,):
        raise ValueError("Input quaternion must be a 1D array with 4 elements.")
    return 2 * np.arctan2(q[3], q[0])

def pure_yaw_quaternion_from_yaw_radians(yaw):
    """ Convert yaw angle to a quaternion. 
    
    This function creates a pure yaw quaternion from a yaw angle in radians.
    A pure yaw quaternion is defined as:
        q = [cos(yaw/2), 0, 0, sin(yaw/2)]
        where yaw is the angle in radians.
    
    Args:
        yaw (float): The yaw angle in radians.

    Returns:
        np.ndarray: A quaternion representing the pure yaw rotation, a 1D array of shape (4,).
        
    Raises:
        ValueError: If the input yaw is not a numeric value.    
    """
    # if not isinstance(yaw, (int, float)):
    #     raise ValueError("Input yaw must be a numeric value (int or float).")
    
    half_yaw = yaw / 2.0
    return np.array([np.cos(half_yaw), 0, 0, np.sin(half_yaw)])

def shortest_path_yaw_quaternion(current_yaw, desired_yaw):
    """ Calculate the shortest path between two yaw angles using quaternions. """
    q_current = quaternion_normalize(pure_yaw_quaternion_from_yaw_radians(current_yaw)) #unit pure yaw quaternion from current yaw angle
    q_desired = quaternion_normalize(pure_yaw_quaternion_from_yaw_radians(desired_yaw)) #unit pure yaw quaternion from current yaw angle

    q_error = quaternion_multiply(q_desired, quaternion_conjugate(q_current)) #yaw error quaternion = desired * conj(current)
    q_error_normalized = quaternion_normalize(q_error) #normalize yaw error quaternion
    q_error_shortest = quaternion_shortest_path(q_error_normalized) #shortest path for the yaw error quaternion
    return yaw_radians_from_pure_yaw_quaternion(q_error_shortest) #return yaw error in radians from the shortest path yaw error quaternion


# ~~ The following functions handle yaw operations in radians only ~~
def normalize_angle_rads(angle: float) -> float:
    """ Normalize the angle to the range [-pi, pi].
    
    This function takes an angle in radians and normalizes it to the range [-pi, pi].


    Args:
        angle (float): The angle in radians to normalize.

    Returns:
        float: The normalized angle in radians, within the range [-pi, pi].
        
    Raises:
        ValueError: If the input angle is not a numeric value (int or float).
    """
    if not isinstance(angle, (int, float)):
        raise ValueError("Input angle must be a numeric value (int or float).")
    return m.atan2(m.sin(angle), m.cos(angle))

def shortest_path_yaw_rads(current_yaw: float, desired_yaw: float) -> float:
    """ Calculate the shortest path to the desired yaw angle.

    This function computes the shortest path yaw error between the current yaw and the desired yaw.
    It normalizes both angles to the range [-pi, pi] and calculates the difference.
    The result is the shortest path yaw error in radians.

    Args:
        current_yaw (float): The current yaw angle in radians.
        desired_yaw (float): The desired yaw angle in radians.

    Returns:
        float: The shortest path yaw error in radians, normalized to the range [-pi, pi].

    Raises:
        ValueError: If either input is not a numeric value (int or float).
    """

    if not (isinstance(current_yaw, (int, float)) and isinstance(desired_yaw, (int, float))):
        raise ValueError("Both current_yaw and desired_yaw must be numeric values (int or float).")

    current_yaw = normalize_angle_rads(current_yaw)
    desired_yaw = normalize_angle_rads(desired_yaw)
    
    delta_yaw = normalize_angle_rads(desired_yaw - current_yaw)
    
    return delta_yaw
