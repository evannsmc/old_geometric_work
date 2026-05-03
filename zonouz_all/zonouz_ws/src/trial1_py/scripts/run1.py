#! /home/factslab-egmc/miniforge3/envs/zonouz/bin/python3

# learn from: https://github.com/fdcl-gwu/uav_geometric_control/blob/master/python/controller.py
# and https://github.com/davidegorbani/geometric-controller-simulation/blob/main/geom_cont_Lee.py#L18
import sys
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")
print(f"Python path: {sys.path}")
sys.path.insert(0, '/home/factslab-egmc/miniforge3/envs/zonouz/lib/python3.10/site-packages')  # Adjust this path as needed
print(f"Python path: {sys.path}")

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, ActuatorMotors, VehicleThrustSetpoint, VehicleTorqueSetpoint
from px4_msgs.msg import VehicleOdometry, VehicleStatus, RcChannels

import time
import sys
import traceback
from typing import Optional

import numpy as np  
import math as m
from scipy.spatial.transform import Rotation as R

from trial1_py.utilities import euler_from_quaternion, motor_thrusts_from_force_and_moments, get_throttle_command_from_force
from trial1_py.Logger.Logger import Logger
# from trial1_py.functions_lee import lee_geom_cont

class OffboardControl(Node):
    """Node for controlling a vehicle in offboard mode."""

    def __init__(self, sim: bool) -> None:
        super().__init__('offboard_control_takeoff_and_land')
        
        # Initialize essential variables
        self.sim: bool = sim
        self.GRAVITY: float = 9.806 # m/s^2, gravitational acceleration
        self.get_throttle_command_from_force = get_throttle_command_from_force
        if self.sim:
            print("Using simulator constants and functions")
            from trial1_py.CONSTANTS_SIM import MASS, INERTIA, C_TAU, MOTOR_POS, MOTOR_DIST, YAW_DIR
            self.MASS: float = MASS
            self.INERTIA: np.ndarray = INERTIA  # kg*m^2, inertia matrix
            self.C_TAU: float = C_TAU  # Torque coefficient
            self.MOTOR_POS: np.ndarray = MOTOR_POS  # Rotor layout in meters
            self.MOTOR_DIST: float = MOTOR_DIST  # Distance from center to rotor
            self.YAW_DIR: np.ndarray = YAW_DIR

            # from trial1_py.trial1_py.nr_algorithm_sim import nr_controller as sim_controller
            self.control_method = None # Use the simulation version of the controller

            # The following 3 variables are used to convert between force and throttle commands for the iris drone defined in PX4 stack for gazebo simulation
            self.MOTOR_CONSTANT: float = 0.00000584858 #iris gazebo simulation motor constant
            self.MOTOR_VELOCITY_ARMED: float = 100.0 #iris gazebo motor velocity when armed
            self.MOTOR_INPUT_SCALING: float = 1000.0 #iris gazebo simulation motor input scaling

        elif not self.sim:
            print("Using hardware constants and functions")
            #TODO: do the hardware version of the above here
            # self.control_method = hardware_controller # Use the hardware version of the controller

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
        self.begin_actuator_control = 1000 # (s) time after which we start sending actuator control commands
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
        self.control_period: float = 0.002 # (s) We want 1000Hz for direct control algorithm

        # Timers for my callback functions
        self.offboard_timer = self.create_timer(self.heartbeat_period,
                                                self.offboard_heartbeat_signal_callback) #Offboard 'heartbeat' signal should be sent at 10Hz
        self.control_timer = self.create_timer(self.control_period,
                                               self.control_algorithm_callback) #My control algorithm needs to execute at >= 100Hz

        # Initialize newton-raphson algorithm parameters
        self.last_input: np.ndarray = np.array([[9.7], [0.02], [0.04], [0.07]]) # last input to the controller
        self.T_LOOKAHEAD: float = 0.8 # (s) lookahead time for the controller in seconds
        self.T_LOOKAHEAD_PRED_STEP: float = 0.1 # (s) we do state prediction for T_LOOKAHEAD seconds ahead in intervals of T_LOOKAHEAD_PRED_STEP seconds
        self.INTEGRATION_TIME: float = self.control_period # integration time constant for the controller in seconds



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


        print(f"\n\n\n")
        # Yaw offset of +45 degrees in world frame so that when we take the body frame x axis as aligned with M1 (first CW motor)
        # and when msg.q says we're at 0 yaw, we know we're actually are at 45 degrees in the world frame instead of 0 degrees which is 
        # what we'd have if we took the body +x axis to be between M1 and M4 as it does by default
        r_raw = R.from_quat(msg.q, scalar_first=True)
        # print(f"Raw rotation: {r_raw.as_quat()}")
        # print(f"Raw rotation matrix:\n{r_raw.as_matrix()}")
        # print(f"Raw Euler angles (roll, pitch, yaw): {r_raw.as_euler('xyz', degrees=True)}\n")

        yaw_offset = R.from_euler('z', 45, degrees=True)
        # print(f"Yaw offset: {yaw_offset.as_quat()}")
        # print(f"Yaw offset rotation matrix:\n{yaw_offset.as_matrix()}")
        # print(f"Yaw offset Euler angles (roll, pitch, yaw): {yaw_offset.as_euler('xyz', degrees=True)}\n")

        # Apply yaw in WORLD frame: offset * original
        r_adjusted = yaw_offset * r_raw

        # Euler angles from result
        euler_adjusted = r_adjusted.as_euler('xyz', degrees=False)
        self.roll, self.pitch, yaw = euler_adjusted
        self.yaw = self.adjust_yaw(yaw)  # Adjust yaw to account for full rotations

        # Final rotation object
        r_final = R.from_euler('xyz', [self.roll, self.pitch, self.yaw], degrees=False)
        # print(f"Adjusted Euler angles (roll, pitch, yaw): {r_final.as_euler('xyz', degrees=True)}\n")
        # print(f"Adjusted rotation matrix:\n{r_final.as_matrix()}\n")
        # print(f"Adjusted quaternion (xyzw): {r_final.as_quat()}\n")


        self.rotation_object = r_final  # Store the final rotation object for further use


        self.p = msg.angular_velocity[0]
        self.q = msg.angular_velocity[1]
        self.r = msg.angular_velocity[2]

        self.state_vector = np.array([[self.x, self.y, self.z, self.vx, self.vy, self.vz, self.roll, self.pitch, self.yaw, self.p, self.q, self.r]]).T
        self.output_vector = np.array([[self.x, self.y, self.z, self.yaw]]).T

        self.position = np.array([self.x, self.y, self.z]).reshape(3, 1)
        self.velocity = np.array([self.vx, self.vy, self.vz]).reshape(3, 1)
        self.quat = self.rotation_object.as_quat()  # Quaternion representation (xyzw)
        self.ROT = self.rotation_object.as_matrix()
        self.omega = np.array([self.p, self.q, self.r]).reshape(3, 1)


        # print(f"{self.state_vector=}")
        print(f"{self.output_vector=}")
        print(f"{self.quat = }")
        print(f"{self.roll = }, {self.pitch = }, {self.yaw = }(rads)")
        print(f"{self.rotation_object.as_euler('xyz', degrees=True) = } (degrees)")
        print(f"{self.ROT = }")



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
        for name, val in zip(("m0", "m1", "m2", "m3"), (m0, m1, m2, m3)):
            if not (0 <= val <= 1):
                raise ValueError(
                                f"\n{'=' * 60}"
                                f"\nInvalid input for {name}\n"
                                f"Expected value between 0 and 1\n"
                                f"Received {val}\n"
                                f"{'=' * 60}"
                                )        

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
        
        msg1 = VehicleThrustSetpoint()
        msg1.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg1.xyz = [0.,0.,-1.0]  # Thrust in Newtons
        self.vehicle_thrust_setpoint_publisher.publish(msg1)
        self.get_logger().info(f"Publishing thrust setpoint: {msg1.xyz}")

        msg2 = VehicleTorqueSetpoint()
        msg2.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg2.xyz = [0.0, 0.0, 0.0]  # Torque in Newton-meters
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
            self.publish_position_setpoint(0., 0., -3.0, 0.0)

        elif self.time_from_start <= self.land_time:
            f, M = self.control_administrator()
            self.publish_force_moment_setpoint(f, M)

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
        # print(f"output_vector: {self.output_vector}")
        self.time_from_start = time.time()-self.T0

        ref = np.array([[0.0], [0.0], [-7.0], [0.0]]) # Reference trajectory: [x_d, y_d, z_d, yaw_d]
        print(f"{self.position.shape=}, {self.velocity.shape=}, {self.ROT.shape=}, {self.omega.shape=}")    
        currstate = np.vstack((self.position, self.velocity, self.ROT.reshape(-1,1), self.omega)).reshape(-1, 1) # Current state vector: [x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r]
        currinput = self.last_input # Current input vector: [m0, m1, m2, m3] (motor forces)

        print(f"currstate: {currstate}")
        print(f"currinput: {currinput}")

        ctrl_T0 = time.time()

        # f, M = self.control_method(currstate, currinput, ref, self.T_LOOKAHEAD, self.T_LOOKAHEAD_PRED_STEP, self.INTEGRATION_TIME)
        f, M = 0., [0.0, 0.0, 0.0] # Placeholder for the control method, replace with actual control method call


        control_comp_time = time.time() - ctrl_T0 # Time taken for control computation



        # Log the states, inputs, and reference trajectories for data analysis
        state_input_ref_log_info = [self.time_from_start,
                                    float(self.x), float(self.y), float(self.z), float(self.yaw),
                                    control_comp_time,
                                    f,M]
        self.update_logged_data(state_input_ref_log_info)

        return f, M
    


    def get_throttle_command_from_motor_forces(self, motor_forces: np.ndarray) -> np.ndarray:
        """
        Convert 4 individual motor thrust forces to throttle commands.
        
        Args:
            motor_forces (np.ndarray): shape (4,), individual thrusts in Newtons

        Returns:
            np.ndarray: shape (4,), throttle commands
        """
        throttles = np.zeros(4)

        if self.sim:
            for i in range(4):
                motor_speed = np.clip(np.sqrt(motor_forces[i] / self.MOTOR_CONSTANT), self.MOTOR_VELOCITY_ARMED, self.MOTOR_INPUT_SCALING)
                print(f"Motor {i} speed: {motor_speed}")
                throttles[i] = (motor_speed - self.MOTOR_VELOCITY_ARMED) / self.MOTOR_INPUT_SCALING
            return throttles
        
        else:
            a = 0.00705385408507030
            b = 0.0807474474438391
            c = 0.0252575818743285
            for i in range(4):
                throttles[i] = a * motor_forces[i] + b * np.sqrt(motor_forces[i]) + c
            return throttles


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