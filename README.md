# eNeuro_Grip_Targeted
Python code for the numerical simulations of “Gravity and limb geometry shape arm kinematics” (Vandergooten et al., eNeuro, 2026) currently in preparation.

Tested with Python [3.14.7].

## Usage

    python solverGravity.py

## Simulation parameters

| Variable | Type | Description |
|---|---|---|
| `ACTIVATE_Gravity` | bool | Include gravitational torques |
| `ACTIVATE_Coriolis` | bool | Include Coriolis/centripetal torques |
| `CONSTANT_inertia` | bool | Use a constant inertia instead of a configuration-dependent one |
| `ACTIVATE_Viscous` | bool | Include viscous damping |
| `MOVEMENT_LENGTH` | int | Movement amplitude in [cm]. Values used in the paper: 10, 20, 30 |
