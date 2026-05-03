# Old Geometric Control Work

Archived collection of geometric control experiments and implementations for quadrotor control, primarily focused on SE(3) and SO(3) control algorithms.

## Structure

```
├── SO3_Work/                    # Jupyter notebooks for SO(3) controller development
│   ├── WERK.ipynb              # Main SO(3) controller notebook
│   └── old/                    # Previous iterations
│
├── zonouz_all/                 # ROS2 workspaces and related projects
│   ├── gazebo_motor_model_docs/  # Gazebo motor model documentation
│   ├── geometric-controller-simulation/  # Geometric controller simulation
│   ├── llc/                    # Low-level controller workspace
│   │   └── llc_ws/            # ROS2 workspace with px4_offboard_lowlevel
│   ├── SO3_perfection/        # SO3 controller refinements
│   ├── SO3_Work/              # Additional SO3 work
│   ├── zonouz_main/           # Main development workspace
│   └── zonouz_ws/             # Controller workspace with trial implementations
│
└── zonouz_ws/                  # Top-level trial workspace
    └── src/trial1_py/         # Python trial implementations
```

## Dependencies

This repository references several external projects that were used during development:

| Repository | URL | Original Commit |
|------------|-----|-----------------|
| PX4-Autopilot | https://github.com/PX4/PX4-Autopilot.git | `5216453` |
| px4_msgs | https://github.com/PX4/px4_msgs.git | Various |
| px4_ros_com | https://github.com/PX4/px4_ros_com.git | Various |
| px4_offboard_lowlevel | https://github.com/SaxionMechatronics/px4_offboard_lowlevel.git | `82f4a24` |
| geometric-controller-simulation | https://github.com/davidegorbani/geometric-controller-simulation.git | `55cb098` |
| gazebo_motor_model_docs | https://github.com/mvernacc/gazebo_motor_model_docs.git | `5d53753` |

**Note:** PX4-Autopilot is excluded from this repository due to its size (~2.7GB). Clone it separately if needed:
```bash
cd zonouz_all/llc
git clone https://github.com/PX4/PX4-Autopilot.git
cd PX4-Autopilot
git checkout 5216453b392b9f51eca354f29058bdb902d3db94
```

## Related Repositories

- [zonouz_work](https://github.com/evannsm/zonouz_work) - Active development workspace

## Notes

This is an archival repository containing old experimental work. The code may require specific ROS2 and PX4 versions to run properly.
