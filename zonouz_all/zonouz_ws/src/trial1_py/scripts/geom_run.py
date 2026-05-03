#! /home/factslab-egmc/miniforge3/envs/zonouz_ws/bin/python3

# learn from: https://github.com/fdcl-gwu/uav_geometric_control/blob/master/python/controller.py
# and https://github.com/davidegorbani/geometric-controller-simulation/blob/main/geom_cont_Lee.py#L18
import sys
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")
print(f"Python path: {sys.path}")
sys.path.insert(0, '/home/factslab-egmc/miniforge3/envs/zonouz_ws/lib/python3.10/site-packages')  # Adjust this path as needed
# print(f"Python path: {sys.path}")

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy


from px4_msgs.msg import OffboardControlMode, VehicleCommand
from px4_msgs.msg import VehicleOdometry, VehicleStatus, RcChannels
from px4_msgs.msg import TrajectorySetpoint, ActuatorMotors, VehicleThrustSetpoint, VehicleTorqueSetpoint

import time
import sys
import traceback
from typing import Optional

import numpy as np  
# import math as m
from scipy.spatial.transform import Rotation as R
from math import sqrt
from numpy.linalg import inv

from trial1_py.Logger.Logger import Logger
from trial1_py.geom_utilities import get_reference, lee_geom_cont
# from trial1_py.utilities import euler_from_quaternion, motor_thrusts_from_force_and_moments, get_throttle_command_from_force
from trial1_py.geom_utilities import vee_map
from dataclasses import dataclass

@dataclass
class UAVParameters:
    """Container for UAV / mixer constants."""
    zero_position_armed: float       # PWM or rad/s bias
    input_scaling: float             # slope   (PWM/Ω)  or (-) depending on units
    thrust_constant: float           # N·s² / rad²  (k_f)
    moment_constant: float           # m        (k_τ / k_f ratio)
    arm_length: float                # m
    gravity: float                   # m/s² = 9.81
    mass: float                      # kg

class OffboardControl(Node):
    """Node for controlling a vehicle in offboard mode."""

    def __init__(self, sim: bool) -> None:
        super().__init__('offboard_control_takeoff_and_land')
        
        # Initialize essential variables
        self.sim: bool = sim
        self.GRAVITY: float = 9.806 # m/s^2, gravitational acceleration
        # self.get_throttle_command_from_force = get_throttle_command_from_force
        if self.sim:
            print("Using simulator constants and functions")
            self.control_method = lee_geom_cont # Use the sim version of the controller
            self.get_reference = get_reference # Use the sim version of the reference generator


            self.pp = UAVParameters(
                zero_position_armed=10.0,
                input_scaling=1000.0,
                thrust_constant=8.54858e-06,
                moment_constant=0.016,
                arm_length=0.25,
                gravity=9.81,
                mass=2.0
            )



        elif not self.sim:
            print("Using hardware constants and functions")
            #TODO: do the hardware version of the above here
            raise ValueError("Hardware version not implemented yet. Please use the simulation version for now.")

        # Logging related variables
        self.time_log = []
        self.x_log, self.y_log, self.z_log, self.yaw_log = [], [], [], []
        self.ctrl_comp_time_log = []
        self.m0_log, self.m1_log, self.m2_log, self.m3_log = [], [], [], []
        self.f_log, self.M_log = [], [] # force and moment logs
        self.metadata = np.array(['Sim' if self.sim else 'Hardware',
                                ])

##########################################################################################
        # Time variables
        self.T0 = time.time() # (s) initial time of program
        self.time_from_start = time.time() - self.T0 # (s) time from start of program 
        self.begin_actuator_control = 0 # (s) time after which we start sending actuator control commands
        self.land_time = self.begin_actuator_control + 15 # (s) time after which we start sending landing commands

        # Configure QoS profile for publishing and subscribing
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Create publishers
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.actuator_motors_publisher = self.create_publisher(
            ActuatorMotors, '/fmu/in/actuator_motors', qos_profile)
        self.vehicle_thrust_setpoint_publisher = self.create_publisher(
            VehicleThrustSetpoint, '/fmu/in/vehicle_thrust_setpoint', qos_profile)
        self.vehicle_torque_setpoint_publisher = self.create_publisher(
            VehicleTorqueSetpoint, '/fmu/in/vehicle_torque_setpoint', qos_profile)


        # Create subscribers
        self.vehicle_odometry_subscriber = self.create_subscription( #subscribes to odometry data (position, velocity, attitude)
            VehicleOdometry, '/fmu/out/vehicle_odometry', self.vehicle_odometry_subscriber_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status', self.vehicle_status_subscriber_callback, qos_profile)
            
        self.offboard_mode_rc_switch_on: bool = True if self.sim else False   # RC switch related variables and subscriber
        self.MODE_CHANNEL: int = 5 # Channel for RC switch to control offboard mode (-1: position, 0: offboard, 1: land)
        self.rc_channels_subscriber = self.create_subscription( #subscribes to rc_channels topic for software "killswitch" for position v offboard v land mode
            RcChannels, '/fmu/out/rc_channels', self.rc_channel_subscriber_callback, qos_profile
        )
        
        # MoCap related variables
        self.mocap_initialized: bool = False
        self.full_rotations: int = 0

        # PX4 variables
        self.offboard_heartbeat_counter: int = 0
        self.vehicle_status = VehicleStatus()
        # self.takeoff_height = -5.0

        # Callback function time constants
        self.heartbeat_period: float = 0.1 # (s) We want 10Hz for offboard heartbeat signal
        self.control_period: float = 0.005 # (s) We want 1000Hz for direct control algorithm

        # Timers for my callback functions
        self.offboard_timer = self.create_timer(self.heartbeat_period,
                                                self.offboard_heartbeat_signal_callback) #Offboard 'heartbeat' signal should be sent at 10Hz
        self.control_timer = self.create_timer(self.control_period,
                                               self.control_algorithm_callback) #My control algorithm needs to execute at >= 100Hz

        # Initialize control algorithm parameters
        self.last_input: np.ndarray = np.array([[9.7], [0.02], [0.04], [0.07]]) # last input to the controller
        # self.T_LOOKAHEAD: float = 0.8 # (s) lookahead time for the controller in seconds
        # self.T_LOOKAHEAD_PRED_STEP: float = 0.1 # (s) we do state prediction for T_LOOKAHEAD seconds ahead in intervals of T_LOOKAHEAD_PRED_STEP seconds
        # self.INTEGRATION_TIME: float = self.control_period # integration time constant for the controller in seconds



    def rc_channel_subscriber_callback(self, rc_channels):
        """Callback function for RC Channels to create a software 'killswitch' depending on our flight mode channel (position vs offboard vs land mode)"""
        print('In RC Channel Callback')
        flight_mode = rc_channels.channels[self.MODE_CHANNEL-1] # +1 is offboard everything else is not offboard
        self.offboard_mode_rc_switch_on: bool = True if flight_mode >= 0.75 else False


    def adjust_yaw(self, yaw: float) -> float:
        """Adjust yaw angle to account for full rotations and return the adjusted yaw.

        This function keeps track of the number of full rotations both clockwise and counterclockwise, and adjusts the yaw angle accordingly so that it reflects the absolute angle in radians. It ensures that the yaw angle is not wrapped around to the range of -pi to pi, but instead accumulates the full rotations.
        This is particularly useful for applications where the absolute orientation of the vehicle is important, such as in control algorithms or navigation systems.
        The function also initializes the first yaw value and keeps track of the previous yaw value to determine if a full rotation has occurred.

        Args:
            yaw (float): The yaw angle in radians from the motion capture system after being converted from quaternion to euler angles.

        Returns:
            psi (float): The adjusted yaw angle in radians, accounting for full rotations.
        """        
        mocap_psi = yaw
        psi = None

        if not self.mocap_initialized:
            self.mocap_initialized = True
            self.prev_mocap_psi = mocap_psi
            psi = mocap_psi
            return psi

        # MoCap angles are from -pi to pi, whereas the angle state variable should be an absolute angle (i.e. no modulus wrt 2*pi)
        #   so we correct for this discrepancy here by keeping track of the number of full rotations.
        if self.prev_mocap_psi > np.pi*0.9 and mocap_psi < -np.pi*0.9: 
            self.full_rotations += 1  # Crossed 180deg in the CCW direction from +ve to -ve rad value so we add 2pi to keep it the equivalent positive value
        elif self.prev_mocap_psi < -np.pi*0.9 and mocap_psi > np.pi*0.9:
            self.full_rotations -= 1 # Crossed 180deg in the CW direction from -ve to +ve rad value so we subtract 2pi to keep it the equivalent negative value

        psi = mocap_psi + 2*np.pi * self.full_rotations
        self.prev_mocap_psi = mocap_psi
        
        return psi


    def vehicle_odometry_subscriber_callback(self, msg) -> None:
        """Callback function for vehicle odometry topic subscriber."""
        self.x = msg.position[0]
        self.y = msg.position[1]
        self.z = msg.position[2] #+ (2.25 * self.sim) # Adjust z for simulation, new gazebo model has ground level at around -1.39m 

        self.vx = msg.velocity[0]
        self.vy = msg.velocity[1]
        self.vz = msg.velocity[2]

        print(f"{msg.q=}")
        r_raw = R.from_quat(msg.q, scalar_first=True)
        print(f"Raw rotation: {r_raw.as_quat()}")
        print(f"Raw rotation matrix:\n{r_raw.as_matrix()}")
        print(f"Raw Euler angles (rad) (roll, pitch, yaw): {r_raw.as_euler('xyz', degrees=False)}\n")


        T = np.diag([1, -1, -1])
        r_raw = R.from_quat(msg.q, scalar_first=True)
        r_adjusted = T @ r_raw.as_matrix()
        self.rotation_object = R.from_matrix(r_adjusted)
        print(f"Adjusted rotation matrix:\n{self.rotation_object.as_matrix()}")
        print(f"Adjusted Euler angles (rad) (roll, pitch, yaw): {self.rotation_object.as_euler('xyz', degrees=False)}\n")
        self.roll, self.pitch, yaw = self.rotation_object.as_euler('xyz', degrees=False)
        self.yaw = self.adjust_yaw(yaw)
        # exit(0)
        # self.yaw = self.adjust_yaw(yaw)  # Adjust yaw to account for full rotations



        # print(f"\n\n\n")
        # Yaw offset of +45 degrees in world frame so that when we take the body frame x axis as aligned with M1 (first CW motor)
        # and when msg.q says we're at 0 yaw, we know we're actually are at 45 degrees in the world frame instead of 0 degrees which is 
        # what we'd have if we took the body +x axis to be between M1 and M4 as it does by default
        # r_raw = R.from_quat(msg.q, scalar_first=True)
        # # print(f"Raw rotation: {r_raw.as_quat()}")
        # # print(f"Raw rotation matrix:\n{r_raw.as_matrix()}")
        # # print(f"Raw Euler angles (roll, pitch, yaw): {r_raw.as_euler('xyz', degrees=True)}\n")
        # yaw_offset = R.from_euler('z', 45, degrees=True)
        # # print(f"Yaw offset: {yaw_offset.as_quat()}")
        # # print(f"Yaw offset rotation matrix:\n{yaw_offset.as_matrix()}")
        # # print(f"Yaw offset Euler angles (roll, pitch, yaw): {yaw_offset.as_euler('xyz', degrees=True)}\n")
        # # Apply yaw in WORLD frame: offset * original
        # r_adjusted = yaw_offset * r_raw
        # # Euler angles from result
        # euler_adjusted = r_adjusted.as_euler('xyz', degrees=False)
        # self.roll, self.pitch, yaw = euler_adjusted
        # self.yaw = self.adjust_yaw(yaw)  # Adjust yaw to account for full rotations
        # # Final rotation object
        # r_final = R.from_euler('xyz', [self.roll, self.pitch, self.yaw], degrees=False)
        # # print(f"Adjusted Euler angles (roll, pitch, yaw): {r_final.as_euler('xyz', degrees=True)}\n")
        # # print(f"Adjusted rotation matrix:\n{r_final.as_matrix()}\n")
        # # print(f"Adjusted quaternion (xyzw): {r_final.as_quat()}\n")
        # self.rotation_object = r_final  # Store the final rotation object for further use

        # self.roll, self.pitch, yaw = r_raw.as_euler('xyz', degrees=False)  # Get roll, pitch, yaw in radians
        # self.yaw = self.adjust_yaw(yaw)  # Adjust yaw to account for full rotations
        # self.rotation_object = r_raw

        self.p = msg.angular_velocity[0]
        self.q = msg.angular_velocity[1]
        self.r = msg.angular_velocity[2]

        self.state_vector = np.array([[self.x, self.y, self.z, self.vx, self.vy, self.vz, self.roll, self.pitch, self.yaw, self.p, self.q, self.r]]).T
        self.output_vector = np.array([[self.x, self.y, self.z, self.yaw]]).T

        self.position = np.array([self.x, self.y, self.z])
        self.velocity = np.array([self.vx, self.vy, self.vz])
        self.quat = self.rotation_object.as_quat()  # Quaternion representation (xyzw)
        self.ROT = self.rotation_object.as_matrix()
        self.omega = np.array([self.p, self.q, self.r])

        self.geom_state = np.hstack((self.position, self.velocity, self.ROT.flatten(), self.omega))
        # print(f"{self.geom_state=}, {self.geom_state.shape=}")
        # exit(0)
        # print(f"{self.state_vector=}")
        print(f"{self.output_vector=}")
        print(f"{self.quat = }")
        print(f"{self.roll = }, {self.pitch = }, {self.yaw = }(rads)")
        print(f"{self.rotation_object.as_euler('xyz', degrees=True) = } (degrees)")
        print(f"{self.ROT = }")
        # exit(0)


    def vehicle_status_subscriber_callback(self, vehicle_status) -> None:
        """Callback function for vehicle_status topic subscriber."""
        self.vehicle_status = vehicle_status

    def arm(self) -> None:
        """Send an arm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def disarm(self) -> None:
        """Send a disarm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
        self.get_logger().info('Disarm command sent')

    def engage_offboard_mode(self) -> None:
        """Switch to offboard mode."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info("Switching to offboard mode")

    def land(self) -> None:
        """Switch to land mode."""
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Switching to land mode")

    def publish_offboard_control_heartbeat_signal_position(self) -> None:
        """Publish the offboard control mode heartbeat for position-only setpoints."""
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = False
        msg.direct_actuator = False
        self.offboard_control_mode_publisher.publish(msg)
        # self.get_logger().info("Switching to position control mode")

    def publish_offboard_control_heartbeat_signal_actuators(self) -> None:
        """Publish the offboard control mode heartbeat for actuator-only setpoints."""
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = False
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = False
        msg.direct_actuator = True
        self.offboard_control_mode_publisher.publish(msg)
        # self.get_logger().info("Switching to actuator control mode")

    def publish_offboard_control_heartbeat_signal_thrust_moment(self) -> None:
        """Publish the offboard control mode heartbeat for actuator-only setpoints."""
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = False
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = True
        msg.direct_actuator = False
        self.offboard_control_mode_publisher.publish(msg)
        # self.get_logger().info("Switching to force and moment control mode")

    def publish_position_setpoint(self, x: float = 0.0, y: float = 0.0, z: float = -3.0, yaw: float = 0.0) -> None:
        """Publish the trajectory setpoint.

        Args:
            x (float, optional): Desired x position in meters. Defaults to 0.0.
            y (float, optional): Desired y position in meters_. Defaults to 0.0.
            z (float, optional): Desired z position in meters. Defaults to -3.0.
            yaw (float, optional): Desired yaw position in radians. Defaults to 0.0.

        Returns:
            None

        Raises:
            TypeError: If x, y, z, or yaw are not of type float.
        Raises:
            ValueError: If x, y, z are not within the expected range.
        """
        for name, val in zip(("x","y","z","yaw"), (x,y,z,yaw)):
            if not isinstance(val, float):
                raise TypeError(
                                f"\n{'=' * 60}"
                                f"\nInvalid input type for {name}\n"
                                f"Expected float\n"
                                f"Received {type(val).__name__}\n"
                                f"{'=' * 60}"
                                )
               
        # if not (-2.0 <= x <= 2.0) or not (-2.0 <= y <= 2.0) or not (-3.0 <= z <= -0.2):
        #     raise ValueError("x must be between -2.0 and 2.0, y must be between -2.0 and 2.0, z must be between -0.2 and -3.0")
        
        msg = TrajectorySetpoint()
        msg.position = [x, y, z] # position in meters
        msg.yaw = yaw # yaw in radians
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)
        self.get_logger().info(f"Publishing position setpoints {[x, y, z, yaw]}")


    def publish_actuator_setpoint(self, m0: float = 0.0, m1: float = 0.0, m2: float = 0.0, m3: float = 0.0) -> None:

        """Publish the actuator setpoint.

        Args:
            m0 (float): Desired throttle for motor 0.
            m1 (float): Desired throttle for motor 1.
            m2 (float): Desired throttle for motor 2.
            m3 (float): Desired throttle for motor 3.

        Returns:
            None

        Raises:
            ValueError: If m0, m1, m2, or m3 are not within 0-1.
        """
        print(f"{m0=}, {m1=}, {m2=}, {m3=}")

        for name, val in zip(("m0", "m1", "m2", "m3"), (m0, m1, m2, m3)):
            if not (-1. <= val <= 1.):
                raise ValueError(
                                f"\n{'=' * 60}"
                                f"\nInvalid input for {name}\n"
                                f"Expected value between -1. and 1\n"
                                f"Received {val}\n"
                                f"{'=' * 60}"
                                )        
        # exit(0)
        msg = ActuatorMotors()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        # 0th motor seems to be back left motor when we're aligned with quad's 0 yaw position
        # 1st motor seems to be front right motor when we're aligned with quad's 0 yaw position
        # 2nd motor seems to be back right motor when we're aligned with quad's 0 yaw position
        # 3rd motor seems to be front left motor when we're aligned with quad's 0 yaw position
        msg.control = [m0, m1, m2, m3] + 8 * [0.0]
        self.actuator_motors_publisher.publish(msg)
        self.get_logger().info(f"Publishing actuator setpoints: {msg.control}")

    def publish_force_moment_setpoint(self, f: float = 0.0, M: list[float] = [0.0, 0.0, 0.0]) -> None:
        """Publish the force and moment setpoint.
        
        Args:
            f (float): Desired force in Newtons.
            M (float): Desired moment in Newtons.
        
        Returns:
            None
                    
        Raises:
            ValueError: If f is not within 0-1 or M is not within -1 to 1.
        """
        if not (0 <= f <= 1):
            raise ValueError(
                            f"\n{'=' * 60}"
                            f"\nInvalid input for force\n"
                            f"Expected value between 0 and 1\n"
                            f"Received {f}\n"
                            f"{'=' * 60}"
                            )
        if not all(-1 <= m <= 1 for m in M):
            raise ValueError(
                            f"\n{'=' * 60}"
                            f"\nInvalid input for moment\n"
                            f"Expected values between -1 and 1 for each component\n"
                            f"Received {M}\n"
                            f"{'=' * 60}"
                            )
        
        print(f"{f=}, {M=}")
        msg1 = VehicleThrustSetpoint()
        msg1.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg1.xyz = [0.,0.,f]  # Thrust in Newtons (0 to -1)
        self.vehicle_thrust_setpoint_publisher.publish(msg1)
        self.get_logger().info(f"Publishing thrust setpoint: {msg1.xyz}")

        msg2 = VehicleTorqueSetpoint()
        msg2.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg2.xyz = M  # Torque in Newton-meters
        self.vehicle_torque_setpoint_publisher.publish(msg2)
        self.get_logger().info(f"Publishing torque setpoint: {msg2.xyz}")



    def publish_vehicle_command(self, command, **params) -> None:
        """Publish a vehicle command."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

    def offboard_heartbeat_signal_callback(self) -> None:
        """Callback function for the heartbeat signals that maintains flight controller in offboard mode and switches between offboard flight modes."""
        self.time_from_start = time.time() - self.T0

        if not self.offboard_mode_rc_switch_on: #integration of RC 'killswitch' for offboard to send heartbeat signal, engage offboard, and arm
            print(f"Offboard Callback: RC Flight Mode Channel {self.MODE_CHANNEL} Switch Not Set to Offboard (-1: position, 0: offboard, 1: land) ")
            self.offboard_heartbeat_counter = 0
            return

        if self.time_from_start <= self.begin_actuator_control:
            self.publish_offboard_control_heartbeat_signal_position()
        elif self.time_from_start <= self.land_time:  
            self.publish_offboard_control_heartbeat_signal_thrust_moment()
        elif self.time_from_start > self.land_time:
            self.publish_offboard_control_heartbeat_signal_position()
        else:
            raise ValueError("Unexpected time_from_start value")

        if self.offboard_heartbeat_counter <= 10:
            if self.offboard_heartbeat_counter == 10:
                self.engage_offboard_mode()
                self.arm()
            self.offboard_heartbeat_counter += 1

        
        
    def control_algorithm_callback(self) -> None:
        """Callback function to handle control algorithm once in offboard mode."""

        if not (self.offboard_mode_rc_switch_on and (self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD) ):
            print(f"Not in offboard mode.\n"
                  f"Current state: {self.vehicle_status.nav_state}\n"
                  f"Expected offboard state: {VehicleStatus.NAVIGATION_STATE_OFFBOARD}\n"
                  f"Offboard RC switch status: {self.offboard_mode_rc_switch_on}")
            return

        if self.time_from_start <= self.begin_actuator_control:
            xt = 1 * self.time_from_start if self.time_from_start < 20 else 5
            self.publish_position_setpoint(0., 0., -3.0, 0.)

        elif self.time_from_start <= self.land_time:
            throttle = self.control_administrator()
            # self.publish_force_moment_setpoint(f, M)
            # valmin = 0.715
            # valmax = 0.745
            # zval = 0.
            # spinval = 0.2

            # m0, m1, m2, m3 = zval, zval, spinval, zval  # Example values for motor setpoints
            # self.publish_actuator_setpoint(m0, m1, m2, m3)  # Publish the actuator setpoint with the example values
            self.publish_actuator_setpoint(throttle[0], throttle[1], throttle[2], throttle[3])
        elif self.time_from_start > self.land_time:
            print("Landing...")
            self.publish_position_setpoint(0.0, 0.0, -0.5, 0.0)
            if abs(self.x) < 0.2 and abs(self.y) < 0.2 and abs(self.z) <= 0.52:
                print("Vehicle is close to the ground, preparing to land.")
                self.land()                    
                exit(0)

        else:
            raise ValueError("Unexpected time_from_start value")

    def control_administrator(self):
        self.time_from_start = time.time()-self.T0

        print(f"Current State: {self.state_vector}, Current Input: {self.last_input}, Time from start: {self.time_from_start:.2f}s")
        ctrl_T0 = time.time()
        self.controller()
        control_comp_time = time.time() - ctrl_T0 # Time taken for control computation


        # FFS = self.fM2forces_matrix @ U
        # print(f"FFS: {FFS}")
        # TTS = self.get_throttle_command_from_motor_forces(FFS)
        # print(f"TTS: {TTS}")
        # exit(0)
        # Log the states, inputs, and reference trajectories for data analysis
        state_input_ref_log_info = [self.time_from_start,
                                    float(self.x), float(self.y), float(self.z), float(self.yaw),
                                    control_comp_time,
                                    f, M]
        self.update_logged_data(state_input_ref_log_info)

        return throttle  # Return the force and moments for publishing
    

    def controller(self):
        t = self.time_from_start
        z = self.geom_state
        ref = np.array([
            0.0, 0.0, -3.0,  # xd
            0.0, 0.0, 0.0,   # vd
            0.0, 0.0, 0.0,   # ad
            0.0, 0.0, 0.0,   # jd
            0.0, 0.0, 0.0,   # sd
            1.0, 0.0, 0.0,   # b1d
            0.0             # yaw rate
        ])

        wrench = self.control_mine(z, ref)
        print(f"Control wrench: {wrench}")

        throttles, norm_torque_thrust = self.func_px4_sitl_inverse_quadrotor_x(wrench)
        print(f"Throttles: {throttles}, Normalized Torque/Thrust: {norm_torque_thrust}")

        # Convert motor velocities squared to motor velocities    
        throttle = np.zeros(4)
        U= np.zeros(4)

        exit(0)
        return throttle, U[0], U[1:]
        
    def func_px4_sitl_inverse_quadrotor_x(
        self,
        wrench: np.ndarray,             # shape (4,), order: [τx, τy, τz,  Fz]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Replicates the 'inverse' part of PX4's mixer for an X-quad.

        Returns
        -------
        throttles : np.ndarray shape (4,)
            Command to each rotor (same unit that PX4 mixer expects,
            here we treat it as 'PWM minus PWM_MIN', i.e. 0-to-(PWM_MAX-PWM_MIN)).
        norm_torque_thrust : np.ndarray shape (4,)
            Mixer-internal 'normalized' vector (same output as pinv(mixing_matrix)*thr).
        """
        # --- helper shortcuts -------------------------------------------------- #

        p = self.pp
        k_f = p.thrust_constant
        k_m = p.moment_constant
        L   = p.arm_length
        print(f"{k_f=}, {k_m=}, {L=}")
        # Rotor-velocity-to-{τx,τy,τz,Fz} matrix for an X configuration
        kS = np.sin(np.deg2rad(45.0))
        A  = np.array([[-kS,  kS,  kS, -kS],   # τ_x  sign pattern
                    [-kS,  kS, -kS,  kS],   # τ_y
                    [-1., -1.,  1.,  1.],   # τ_z  (CW/CCW)
                    [ 1.,  1.,  1.,  1.]])  # F_z
        H = np.diag([L*k_f, L*k_f, k_m*k_f, k_f])  # physical scaling
        A = H @ A                                # (4×4)

        # ω² = A⁻¹ * wrench
        omega_sq = np.linalg.pinv(A) @ wrench
        # Numerical guard
        omega_sq = np.clip(omega_sq, a_min=0.0, a_max=None)
        omega    = np.sqrt(omega_sq)

        # Map rotor speed to 'throttle' the same way PX4-SITL does
        throttles = (omega - p.zero_position_armed) / p.input_scaling

        # --------------------------------------------------------------------- #
        # Normalized torque/thrust (PX4 mixer internal)                         #
        # --------------------------------------------------------------------- #
        mixing_matrix = np.array([
            [-0.495384, -0.707107, -0.765306,  1.0],
            [ 0.495384,  0.707107, -1.0     ,  1.0],
            [ 0.495384, -0.707107,  0.765306,  1.0],
            [-0.495384,  0.707107,  1.0     ,  1.0]
        ])
        norm_torque_thrust = np.linalg.pinv(mixing_matrix) @ throttles

        return throttles, norm_torque_thrust


    # @jit
    def control_mine(self, state: np.ndarray, ref: np.ndarray) -> np.ndarray:

        # Define control gains
        kX: float = 16.0
        kV: float = 16.0
        kR: float = 8.81
        kOmega: float = 2.54
        m: float = 2.0
        # J = np.diag((0.08612, 0.08612, 0.16088))  # Moment of inertia matrix for the quadrotor
        J: np.ndarray = np.array([  # Inertia matrix for the quadrotor
                        [0.02166667, 0, 0],
                        [0, 0.02166667, 0],
                        [0, 0, 0.04]
                        ])  # (kg*m^2) inertia matrix

        g= 9.81  # Gravitational acceleration (m/s^2)
        e3 = np.array([0.0, 0.0, 1.0])  # Unit vector in the z direction

        # Get the state variables from the state vector
        x: np.ndarray = state[:3]
        v: np.ndarray = state[3:6]
        r: R = R.from_matrix(state[6:15].reshape(3, 3))  # convert from matrix to rotation object
        omega: np.ndarray = state[15:]
        # #print(f"{x=}\n{v=}\n{r.as_matrix()=}\n{omega=}")


        # Get the reference state variables from the reference vector
        xd: np.ndarray = ref[:3]
        vd: np.ndarray = ref[3:6]
        ad: np.ndarray = ref[6:9]
        jd: np.ndarray = ref[9:12]
        sd: np.ndarray = ref[12:15]
        b1d_raw: np.ndarray = ref[15:18]
        W: np.ndarray = ref[18]
        # #print(f"""Reference at time {t}:
        #                 x: {xd}
        #                 v: {vd}
        #                 a: {ad}
        #                 j: {jd}
        #                 s: {sd}
        #                 b1d: {b1d_raw}
        #                 W: {W}""")

        # Define error in position and velocity
        eX: np.ndarray = x - xd
        eV: np.ndarray = v - vd
        # #print(f"Position error: {eX}, Velocity error: {eV}")
        # #print(f"-kX * eX: {-kX * eX}, -kV * eV: {-kV * eV}, m*g*e3: {m * g * e3}, m*ad: {m * ad}")

        b3d_f: np.ndarray = -kX*eX - kV*eV - m*g*e3 + m*ad
        # #print(f"Desired force vector b3d_f: {b3d_f}")
        b3d: np.ndarray = b3d_f / np.linalg.norm(b3d_f)  # normalize to get unit vector
        # #print(f"Normalized desired force vector b3d: {b3d}")

        b2d: np.ndarray = np.cross(b3d, b1d_raw)
        b2d: np.ndarray = (b2d / np.linalg.norm(b2d))  # normalize to get unit vector

        b1d: np.ndarray = np.cross(b2d, b3d)
        b1d: np.ndarray = (b1d / np.linalg.norm(b1d))  # normalize to get unit vector
        # #print(f"b1d: {b1d}, b2d: {b2d}, b3d: {b3d}")
        # Define desired rotation matrix
        R_d: R = R.from_matrix(np.column_stack((b1d, b2d, b3d)))

        euler_d: np.ndarray = R_d.as_euler('xyz', degrees=True)
        #print(f"Desired Euler angles (degrees): {euler_d}")
        # rotation_ref_log[i] = euler_d  # store the desired Euler angles in the log

        f: np.ndarray = -(b3d_f.T).dot(R_d.as_matrix() @ e3)
        # print(f"Desired force: {f}, shape: {f.shape}")

        # Compute the attitude error
        RdM: np.ndarray = R_d.as_matrix()
        RM: np.ndarray = r.as_matrix()
        attitude_error: np.ndarray = RdM.T @ RM - RM.T @ RdM
        eR: np.ndarray = .5 * vee_map(attitude_error)
        # #print(f"Attitude error: {eR}")


        # Compute the angular velocity error
        h_w: np.ndarray = (m/f) * (jd - (b3d.T @ jd)*b3d)
        # #print(f"h_w: {h_w}")
        p_d: np.ndarray = -h_w.T @ b2d
        q_d: np.ndarray = h_w.T @ b1d
        r_d: np.ndarray = W
        # #print(f"Desired angular velocities: p_d: {p_d}, q_d: {q_d}, r_d: {r_d}")
        # #print(f"p_d shape: {p_d.shape}, q_d shape: {q_d.shape}, r_d shape: {r_d.shape}")

        omega_d: np.ndarray = np.array([p_d, q_d, r_d])
        #print(f"omega_d: {omega_d}")
        eW: np.ndarray = omega - r.as_matrix().T @ R_d.as_matrix() @ omega_d
        # #print(f"Angular velocity error eW: {eW}")


        # Compute coriolis dynamic compensation term to undo the natural coriolis torques
        coriolis_compensation: np.ndarray = (np.cross(omega, (J @ omega)))
        # #print(f"Coriolis compensation: {coriolis_compensation}")

        # Compute angular acceleration feedforward term from snap to follow the desired angular trajectory even if we have zero attitude or angular velocity error
        omega_d_plane: np.ndarray = np.cross(omega_d, b3d)  # angular velocity in the plane of b3d
        b3: np.ndarray = np.asarray(r.as_matrix() @ e3)  # b3 in body frame
        h_w_dot_inner: np.ndarray = (b3.T @ jd) * omega_d_plane + (omega_d_plane.T @ jd + b3.T @ sd) * b3d
        h_w_dot: np.ndarray = (m / f) * (sd - h_w_dot_inner)
        p_dot: np.ndarray = -h_w_dot.T @ b2d - h_w.T @ np.cross(omega_d, b2d)
        q_dot: np.ndarray = h_w_dot.T @ b1d + h_w.T @ np.cross(omega_d, b1d)
        r_dot: float = 0
        omega_dot: np.ndarray = np.hstack([p_dot, q_dot, r_dot])
        # #print(f"Desired angular acceleration: {omega_dot} with shape {omega_dot.shape}")

        ff: np.ndarray = - J @ (self.hat_map(omega) @ r.as_matrix().T @ R_d.as_matrix() @ omega_d - r.as_matrix().T @ R_d.as_matrix() @ omega_dot)
        # print(f"Feedforward term ff: {ff}, shape: {ff.shape}")
        M: np.ndarray = -kR * eR - kOmega * eW + coriolis_compensation + ff  # total moment
        # print(f"{kR * eR=}, {kOmega * eW=}, {coriolis_compensation=}, {ff=}")
        # print(f"Computed moments M: {M}, shape: {M.shape}")
        return np.hstack((M, f))  # combine force and moments into a single output vector


    def hat_map(self, v: np.ndarray) -> np.ndarray:
        """Create a skew-symmetric matrix from a vector."""
        if v.shape != (3,):
            raise ValueError(f"Input vector must be of shape (3,), got {v.shape}")
        return np.array([[0, -v[2], v[1]],
                         [v[2], 0, -v[0]],
                         [-v[1], v[0], 0]])
    def get_ref(self):
        x_des = np.array([0, 0, -3])
        x_d_des = np.array([0, 0, 0])
        x_2d_des = np.array([0, 0, 0])
        x_3d_des = np.array([0, 0, 0])
        x_4d_des = np.array([0, 0, 0])
        b1_dir = np.array([1, 0, 0])
        b1_dir_dot = np.array([0, 0, 0])
        b1_dir_ddot = np.array([0, 0, 0])

        return x_des, x_d_des, x_2d_des, x_3d_des, x_4d_des, b1_dir, b1_dir_dot, b1_dir_ddot



# ~~ The following functions handle the log update and data retrieval for analysis ~~
    def update_logged_data(self, data):
        print("Updating Logged Data")
        self.time_log.append(data[0])
        self.x_log.append(data[1])
        self.y_log.append(data[2])
        self.z_log.append(data[3])
        self.yaw_log.append(data[4])
        self.ctrl_comp_time_log.append(data[5])
        # self.m0_log.append(data[6])
        # self.m1_log.append(data[7])
        # self.m2_log.append(data[8])
        # self.m3_log.append(data[9])
        self.f_log.append(data[6])
        self.M_log.append(data[7])

    def get_time_log(self): return np.array(self.time_log).reshape(-1, 1)
    def get_x_log(self): return np.array(self.x_log).reshape(-1, 1)
    def get_y_log(self): return np.array(self.y_log).reshape(-1, 1)
    def get_z_log(self): return np.array(self.z_log).reshape(-1, 1)
    def get_yaw_log(self): return np.array(self.yaw_log).reshape(-1, 1)
    def get_ctrl_comp_time_log(self): return np.array(self.ctrl_comp_time_log).reshape(-1, 1)
    # def get_m0_log(self): return np.array(self.m0_log).reshape(-1, 1)
    # def get_m1_log(self): return np.array(self.m1_log).reshape(-1, 1)
    # def get_m2_log(self): return np.array(self.m2_log).reshape(-1, 1)
    # def get_m3_log(self): return np.array(self.m3_log).reshape(-1, 1)
    def get_f_log(self): return np.array(self.f_log).reshape(-1, 1)
    def get_M_log(self): return np.array(self.M_log).reshape(-1, 1)
    def get_metadata(self): return self.metadata.reshape(-1, 1)




# ~~ Entry point of the code -> Initializes the node and spins it. Also handles exceptions and logging ~~
def main(args=None):
    sim: Optional[bool] = None
    logger = None 

    def shutdown_logging():
        print(
              f"Interrupt/Error/Termination Detected, Triggering Logging Process and Shutting Down Node...\n"
              f"{'=' * 65}"
              )
        if logger:
            logger.log(offboard_control)
        offboard_control.destroy_node()
        rclpy.shutdown()

    try:

        print(              
            f"{65 * '='}\n"
            f"Initializing ROS 2 node: '{__name__}' for offboard control\n"
            f"{65 * '='}\n"
        )

        # Figure out if in simulation or hardware mode to set important variables to the appropriate values
        sim_val = int(input("Are you using the simulator? Write 1 for Sim and 0 for Hardware: "))
        if sim_val not in (0, 1):
            raise ValueError(
                            f"\n{65 * '='}\n"
                            f"Invalid input for sim: {sim_val}, expected 0 or 1\n"
                            f"{65 * '='}\n")
        sim = bool(sim_val)
        print(f"{'SIMULATION' if sim else 'HARDWARE'}")

        rclpy.init(args=args)
        offboard_control = OffboardControl(sim)

        logger = Logger([sys.argv[1]])  # Create logger with passed filename
        rclpy.spin(offboard_control)    # Spin the ROS 2 node

    except KeyboardInterrupt:
        print(
              f"\n{65 * '='}\n"
              f"Keyboard interrupt detected (Ctrl+C), exiting...\n"
              )
    except Exception as e:
        # print(f"\nError in main: {e}")
        traceback.print_exc()
    finally:
        shutdown_logging()
        print("\nNode has shut down.")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\nError in __main__: {e}")
        traceback.print_exc()