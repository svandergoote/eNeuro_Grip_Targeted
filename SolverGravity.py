import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from math import *
import casadi as ca
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib import cm


def kinematic_params(body_mass, body_height):
    m1 = body_mass * 0.028
    m2 = body_mass * 0.022
    l1 = 0.186 * body_height
    l2 = 0.22 * body_height
    s1 = 0.436 * l1
    s2 = 0.682 * l2
    I1 = m1 * (l1 * 0.322) ** 2
    I2 = m2 * (l2 * 0.468) ** 2
    return I1, I2, m1, m2, l1, l2, s1, s2


I1, I2, m1, m2, l1, l2, s1, s2 = kinematic_params(80, 1.8)

k = 0.06

a1 = I1 + I2 + m2 * l1 * l1 + m2 * s2 * s2 + m1 * s1 * s1
a2 = m2 * l1 * s2
a3 = I2 + m2 * s2 * s2


def delete_axis(ax, sides=["left", "right", "bottom", "top"]):
    for side in sides:
        ax.spines[side].set_visible(False)


def compute_angles_from_cartesian(x, y, l1=l1 * 100, l2=l2 * 100):
    """
    Computes h1 using the given equation.

    Parameters:
        x (float): x-coordinate of the end effector.
        y (float): y-coordinate of the end effector.
        l1 (float): Length of the first link.
        l2 (float): Length of the second link.

    Returns:
        h1 (float): Computed angle in radians.
    """

    r_squared = x**2 + y**2
    r = np.sqrt(r_squared)

    cos_shoulder = (r_squared + l1**2 - l2**2) / (2 * l1 * r)
    cos_shoulder = np.clip(cos_shoulder, -1.0, 1.0)

    h1 = np.arctan2(y, x) - np.arccos(cos_shoulder)

    cos_elbow = (l1**2 + l2**2 - r_squared) / (2 * l1 * l2)
    cos_elbow = np.clip(cos_elbow, -1.0, 1.0)

    epsilon = 1e-6
    if abs(r - (l1 + l2)) < epsilon:
        h2 = 0.0
    else:
        h2 = np.pi - np.arccos(cos_elbow)

    return h1, h2


def compute_absolute_velocity(x, y, dt):
    """
    Computes the absolute velocity (magnitude) in the X-Y plane.

    Parameters:
    - x (array-like): X-coordinates over time
    - y (array-like): Y-coordinates over time
    - dt (float): Time step between each sample

    Returns:
    - np.ndarray: Array of absolute velocity values
    """

    dx = np.diff(x)
    dy = np.diff(y)

    vx = dx / dt
    vy = dy / dt

    velocity = np.sqrt(vx**2 + vy**2)
    velocity = np.insert(velocity, 0, 0.0)

    return velocity


def optimizationofmpcproblem(
    dt, Horizon, wp, r1, r2, end, estimate_now, direction, add_endmass, inertia, opts
):

    theta = ca.SX.sym("theta", 2)
    omega = ca.SX.sym("omega", 2)
    tau = ca.SX.sym("tau", 2)
    state = ca.vertcat(theta, omega, tau)

    u = ca.SX.sym("u", 2)
    control = ca.vertcat(u)

    cos_elbow = ca.cos(theta[1])
    sin_elbow = ca.sin(theta[1])
    cos_shoulder = ca.cos(theta[0])
    cos_both = ca.cos(theta[1] + theta[0])
    if add_endmass:
        m = 0.8 if g == 0 else 0.4
        a4 = m * (l1 * l1 + l2 * l2)
        a5 = m * (l1 * l2)
        a6 = m * (l2 * l2)

        if np.any(inertia):
            Minv = ca.inv(ca.SX(inertia))

        else:
            DetM = (
                (a1 + a4) * (a3 + a6)
                - (a3 + a6) * (a3 + a6)
                - (a2 + a5) * (a2 + a5) * cos_elbow * cos_elbow
            )
            Minv = (1 / DetM) * ca.reshape(
                ca.vertcat(
                    a3 + a6,
                    -(a3 + a6) - (a2 + a5) * cos_elbow,
                    -(a3 + a6) - (a2 + a5) * cos_elbow,
                    (a1 + a4) + 2 * (a2 + a5) * cos_elbow,
                ),
                2,
                2,
            )
        if ACTIVATE_Coriolis:
            C = ca.vertcat(
                -omega[1] * (2 * omega[0] + omega[1]) * (a2 + a5) * sin_elbow,
                omega[0] * omega[0] * (a2 + a5) * sin_elbow,
            )
        else:
            C = ca.vertcat(0, 0)

        G = ca.vertcat(
            g
            * (
                m1 * s1 * cos_shoulder
                + m2 * (s2 * cos_both + l1 * cos_shoulder)
                + m * (l2 * cos_both + l1 * cos_shoulder)
            ),
            g * (m2 * s2 + m * l2) * cos_both,
        )
    else:
        if np.any(inertia):
            Minv = ca.inv(ca.SX(inertia))
        else:
            DetM = a1 * a3 - a3 * a3 - a2 * a2 * cos_elbow * cos_elbow
            Minv = (1 / DetM) * ca.reshape(
                ca.vertcat(
                    a3,
                    -a3 - a2 * cos_elbow,
                    -a3 - a2 * cos_elbow,
                    a1 + 2 * a2 * cos_elbow,
                ),
                2,
                2,
            )
        if ACTIVATE_Coriolis:
            C = ca.vertcat(
                -omega[1] * (2 * omega[0] + omega[1]) * a2 * sin_elbow,
                omega[0] * omega[0] * a2 * sin_elbow,
            )
        else:
            C = ca.vertcat(0, 0)

        G = ca.vertcat(
            g * (m1 * s1 * cos_shoulder + m2 * (s2 * cos_both + l1 * cos_shoulder)),
            g * m2 * s2 * cos_both,
        )

    if ACTIVATE_Viscous:
        Bdyn = ca.reshape(ca.vertcat(0.1, 0.025, 0.025, 0.1), 2, 2)
    else:
        Bdyn = ca.reshape(ca.vertcat(0, 0, 0, 0), 2, 2)
    joint_acc = Minv @ (tau - C - Bdyn @ omega - G)
    kdot = (u - tau) / k
    xdot = ca.vertcat(omega, joint_acc, kdot)

    # System dynamics
    f = ca.Function("f", [state, control], [xdot])

    # Define optimization variables
    opti = ca.Opti()
    X = opti.variable(6, Horizon + 1)
    U = opti.variable(2, Horizon)

    # Initial and target states
    X0 = opti.parameter(6)
    Xend = l1 * 100 * np.cos(end[0]) + l2 * 100 * np.cos(end[0] + end[1])
    Yend = l1 * 100 * np.sin(end[0]) + l2 * 100 * np.sin(end[0] + end[1])
    X_targ = np.array([end[0], end[1], 0, 0])

    # Objective function and constraints
    cost = 0
    for timestep_idx in range(Horizon):

        x_k = X[:, timestep_idx]
        u_k = U[:, timestep_idx]

        # Current cartesian positions
        Xcurr = l1 * 100 * np.cos(x_k[0]) + l2 * 100 * np.cos(x_k[0] + x_k[1])
        Ycurr = l1 * 100 * np.sin(x_k[0]) + l2 * 100 * np.sin(x_k[0] + x_k[1])

        # Current acceleration
        cos_elbow_k = ca.cos(x_k[1])
        sin_elbow_k = ca.sin(x_k[1])
        cos_shoulder_k = ca.cos(x_k[0])
        cos_both_k = ca.cos(x_k[1] + x_k[0])

        if add_endmass:
            m = 0.8 if g == 0 else 0.4
            a4 = m * (l1 * l1 + l2 * l2)
            a5 = m * (l1 * l2)
            a6 = m * (l2 * l2)

            if np.any(inertia):
                Minv_k = ca.inv(ca.MX(inertia))
            else:
                DetM_k = (
                    (a1 + a4) * (a3 + a6)
                    - (a3 + a6) * (a3 + a6)
                    - (a2 + a5) * (a2 + a5) * cos_elbow_k * cos_elbow_k
                )
                Minv_k = ca.mtimes(
                    1 / DetM_k,
                    ca.reshape(
                        ca.vertcat(
                            a3 + a6,
                            -(a3 + a6) - (a2 + a5) * cos_elbow_k,
                            -(a3 + a6) - (a2 + a5) * cos_elbow_k,
                            (a1 + a4) + 2 * (a2 + a5) * cos_elbow_k,
                        ),
                        2,
                        2,
                    ),
                )

            if ACTIVATE_Coriolis:
                C_k = ca.vertcat(
                    -x_k[3] * (2 * x_k[2] + x_k[3]) * (a2 + a5) * sin_elbow_k,
                    x_k[2] * x_k[2] * (a2 + a5) * sin_elbow_k,
                )
            else:
                C_k = ca.vertcat(0, 0)

            G_k = ca.vertcat(
                g
                * (
                    m1 * s1 * cos_shoulder_k
                    + m2 * (s2 * cos_both_k + l1 * cos_shoulder_k)
                    + m * (l2 * cos_both_k + l1 * cos_shoulder_k)
                ),
                g * (m2 * s2 + m * l2) * cos_both_k,
            )

        else:
            if np.any(inertia):
                Minv_k = ca.inv(ca.MX(inertia))
            else:
                DetM_k = a1 * a3 - a3 * a3 - a2 * a2 * cos_elbow_k * cos_elbow_k
                Minv_k = ca.mtimes(
                    1 / DetM_k,
                    ca.reshape(
                        ca.vertcat(
                            a3,
                            -a3 - a2 * cos_elbow_k,
                            -a3 - a2 * cos_elbow_k,
                            a1 + 2 * a2 * cos_elbow_k,
                        ),
                        2,
                        2,
                    ),
                )

            if ACTIVATE_Coriolis:
                C_k = ca.vertcat(
                    -x_k[3] * (2 * x_k[2] + x_k[3]) * a2 * sin_elbow_k,
                    x_k[2] * x_k[2] * a2 * sin_elbow_k,
                )
            else:
                C_k = ca.vertcat(0, 0)

            G_k = ca.vertcat(
                g
                * (
                    m1 * s1 * cos_shoulder_k
                    + m2 * (s2 * cos_both_k + l1 * cos_shoulder_k)
                ),
                g * m2 * s2 * cos_both_k,
            )
        if ACTIVATE_Viscous:
            Bdyn_k = ca.reshape(ca.vertcat(0.1, 0.025, 0.025, 0.1), 2, 2)
        else:
            Bdyn_k = ca.reshape(ca.vertcat(0, 0, 0, 0), 2, 2)
        omega_k = x_k[2:4]
        tau_k = x_k[4:6]

        acc_k = Minv_k @ (tau_k - C_k - Bdyn_k @ omega_k - G_k)

        # Smooth-effort cost 
        cost += r1 * (
            ca.fabs(X[2, timestep_idx] * X[4, timestep_idx])
            + ca.fabs(X[3, timestep_idx] * X[5, timestep_idx])
        ) + r2 * ca.sumsqr(acc_k)

        # Optional path constraint cost
        if direction == "Horizontal":
            cost += wp * (Yend - Ycurr) ** 2
        else:
            cost += wp * (Xend - Xcurr) ** 2

        x_next = X[:, timestep_idx] + dt * f(x_k, u_k)
        opti.subject_to(X[:, timestep_idx + 1] == x_next)
        
    # Constraints
    opti.subject_to(X[:, 0] == X0)
    opti.subject_to(X[:4, -1] == X_targ)
    opti.subject_to(f(x_k, u_k)[2:4] == 0)

    if direction == "Vertical_1DOF" or direction == "Vertical_1DOF_initialpos":
        opti.subject_to(X[1, :] < np.rad2deg(2))

    scaling_factor = 1e-4
    opti.minimize(cost*scaling_factor)

    opti.solver("ipopt", opts)
    opti.set_value(X0, estimate_now)
    sol = opti.solve()
    return sol, X, U, f


def MPC(
    Duration,
    start,
    end,
    wp=1e-2,
    r1=1e-4,
    r2=1e-5,
    num_iter=100,
    direction="Horizontal",
    endmass=False,
    inertia=np.zeros((2, 2)),
    opts={},
):

    end = compute_angles_from_cartesian(end[0], end[1])
    start = compute_angles_from_cartesian(start[0], start[1])

    dt = Duration / num_iter
    states = np.zeros((6, num_iter))
    controls = np.zeros((2, num_iter - 1))
    if endmass:
        m = 0.8 if g == 0 else 0.4
        G = np.array(
            [
                g
                * (
                    m1 * s1
                    + m2 * (s2 * np.cos(start[0] + start[1]) + l1 * np.cos(start[0]))
                    + m * (l2 * np.cos(start[0] + start[1]) + l1 * np.cos(start[0]))
                ),
                g * (m2 * s2 + m * l2) * np.cos(start[0] + start[1]),
            ]
        )
    else:
        G = np.array(
            [
                g
                * (
                    m1 * s1 * np.cos(start[0])
                    + m2 * (s2 * np.cos(start[0] + start[1]) + l1 * np.cos(start[0]))
                ),
                g * m2 * s2 * np.cos(start[0] + start[1]),
            ]
        )

    state_now = np.array([start[0], start[1], 0, 0, G[0], G[1]])
    states[:, 0] = state_now

    sol, X_var, U_var, f = optimizationofmpcproblem(
        dt, num_iter, wp, r1, r2, end, state_now, direction, endmass, inertia, opts
    )
    
    states = sol.value(X_var)
    controls = sol.value(U_var)

    s = states[0]
    e = states[1]

    X = np.cos(s + e) * l2 * 100 + np.cos(s) * l1 * 100
    Y = np.sin(s + e) * l2 * 100 + np.sin(s) * l1 * 100

    return X, Y, states, controls


if __name__ == "__main__":
    Movement_duration_data = pd.read_csv(r'Data Tables\MD.csv')

    ALL_DIRECTIONS = [
        "Vertical",
        "Horizontal",
        "Vertical_1DOF_initialpos",
        "Vertical_1DOF",
        "Horizontal_10cm",
        "Vertical_10cm"
    ]
    
    # Simulation parameters 
    SIMULATED_MOVEMENT_DIRECTION = ALL_DIRECTIONS[1]

    ACTIVATE_PATH_CONSTRAINT = False
    ENDPOINTMASS = True
    ACTIVATE_Gravity = True
    ACTIVATE_Coriolis = True
    CONSTANT_inertia = False
    ACTIVATE_Viscous = True
    MOVEMENT_LENGTH = 20  # in cm
    ADDITIONAL_MOVEMENT_DURATION_FACTOR = 0.15
    if SIMULATED_MOVEMENT_DIRECTION in ["Vertical", "Horizontal"]:
        MD_data_pos = np.round(Movement_duration_data[(Movement_duration_data['Gravity'] == ACTIVATE_Gravity) &
                                        (Movement_duration_data['MotionAxis'] == SIMULATED_MOVEMENT_DIRECTION) & 
                                        (Movement_duration_data['Step'] == MOVEMENT_LENGTH/5) & 
                                        (Movement_duration_data['Direction'] == 1)]['mean_MD'],3) 
        MD_data_neg = np.round(Movement_duration_data[(Movement_duration_data['Gravity'] == ACTIVATE_Gravity) &
                                        (Movement_duration_data['MotionAxis'] == SIMULATED_MOVEMENT_DIRECTION) & 
                                        (Movement_duration_data['Step'] == MOVEMENT_LENGTH/5) & 
                                        (Movement_duration_data['Direction'] == -1)]['mean_MD'],3) 
    elif SIMULATED_MOVEMENT_DIRECTION == "Horizontal_10cm":
        MD_data = np.round(np.mean(Movement_duration_data[(Movement_duration_data['Gravity'] == ACTIVATE_Gravity) &
                                        (Movement_duration_data['MotionAxis'] == "Horizontal") & 
                                        (Movement_duration_data['Step'] == MOVEMENT_LENGTH/5)]['mean_MD']),3)
    elif SIMULATED_MOVEMENT_DIRECTION == "Vertical_10cm":
        MD_data = np.round(np.mean(Movement_duration_data[(Movement_duration_data['Gravity'] == ACTIVATE_Gravity) &
                                        (Movement_duration_data['MotionAxis'] == "Vertical") & 
                                        (Movement_duration_data['Step'] == MOVEMENT_LENGTH/5)]['mean_MD']),3)
        
        MOVEMENT_DURATION = MD_data * (1 + ADDITIONAL_MOVEMENT_DURATION_FACTOR) # in seconds
        
        NUM_ITER = int(MOVEMENT_DURATION * 100 * 2)
        dt = MOVEMENT_DURATION / NUM_ITER
        time = np.linspace(0, MOVEMENT_DURATION * 1000, NUM_ITER+1)

    EFFORT_R = 1
    SMOOTH_R = 1/5
    OPTS = {
        "ipopt.linear_solver": "mumps",
        "print_time": 0,

        "ipopt.mu_strategy": "adaptive",

        # Main tolerances
        "ipopt.tol": 1e-5,
        "ipopt.dual_inf_tol": 1e-5,
        "ipopt.constr_viol_tol": 1e-7,
        "ipopt.compl_inf_tol": 1e-7,

        # Accept a nearly feasible/optimal point
        "ipopt.acceptable_tol": 1e-4,#8e-3
        "ipopt.acceptable_dual_inf_tol": 1e-4,#8e-3,
        "ipopt.acceptable_constr_viol_tol": 1e-6,
        "ipopt.acceptable_compl_inf_tol": 1e-6,
        "ipopt.acceptable_iter": 5,

        "ipopt.max_iter": 3000,
        "ipopt.fixed_variable_treatment": "make_constraint",

        "ipopt.hessian_approximation": "limited-memory",


        #"ipopt.linear_solver": "mumps",
        #"print_time": 0,
        #"ipopt.mu_strategy": "adaptive",
        #"ipopt.tol": 5e-6,
        #"ipopt.acceptable_tol": 5e-5,
        #"ipopt.max_iter": 8000,
        #"ipopt.fixed_variable_treatment": "make_constraint",
        #"ipopt.hessian_approximation": "limited-memory",
        #"ipopt.warm_start_init_point": "yes",
    }
    plotting_max_vel = 0.8
    g = "1g" if ACTIVATE_Gravity else "0g"
    FILENAME = SIMULATED_MOVEMENT_DIRECTION + str(MOVEMENT_LENGTH) + g + ".png"

    g = 9.81 if ACTIVATE_Gravity else 0
    movement_ledlengths = int(MOVEMENT_LENGTH / 10)
    number_of_movements = 4 - movement_ledlengths

    WP = 5e-4 if ACTIVATE_PATH_CONSTRAINT else 0
    variation_range = np.linspace(-5, 5, 5)
    starting_positions_list = []
    ending_positions_list = []

    rtpv_values = np.array([-1.0,-1.0,-1.0]);

    if SIMULATED_MOVEMENT_DIRECTION == "Horizontal":

        LED = np.array([32, 42, 52, 62])
        HEIGHT = -25
        plot_titles = np.array(["Close", "Middle", "Far"])
        LED_variations = LED + variation_range[:, np.newaxis]

        for i in range(5):

            start_x = LED_variations[i, :number_of_movements]
            end_x = LED_variations[i, movement_ledlengths:]
            start_positions = np.column_stack(
                (start_x, [HEIGHT] * (number_of_movements))
            )
            end_positions = np.column_stack((end_x, [HEIGHT] * (number_of_movements)))
            starting_positions_list.append(start_positions)
            ending_positions_list.append(end_positions)

    elif SIMULATED_MOVEMENT_DIRECTION == "Vertical":

        LED = np.array([-8.5, 1.5, 11.5, 21.5])
        DEPTH = 50
        LED_variations = LED + variation_range[:, np.newaxis]
        plot_titles = (
            np.array(["Low", "Middle", "High"])
            if MOVEMENT_LENGTH == 10
            else np.array(["Low", "High"])
        )

        for i in range(5):

            start_y = LED_variations[i, :number_of_movements]
            end_y = LED_variations[i, movement_ledlengths:]
            start_positions = np.column_stack(
                ([DEPTH] * (number_of_movements), start_y)
            )
            end_positions = np.column_stack(([DEPTH] * (number_of_movements), end_y))
            starting_positions_list.append(start_positions)
            ending_positions_list.append(end_positions)

    elif SIMULATED_MOVEMENT_DIRECTION == "Vertical_1DOF_initialpos":
        # Reproduce Gentili 2007
        L = (l1 + l2) * 100
        starting_positions = np.array(
            [
                [L * np.cos(np.deg2rad(25)), L * np.sin(np.deg2rad(25))],
                [L * np.cos(np.deg2rad(25)), -L * np.sin(np.deg2rad(25))],
            ]
        )

        ending_positions = np.array(
            [
                [L * np.cos(np.deg2rad(50)), L * np.sin(np.deg2rad(50))],
                [L, 0],
                [L, 0],
                [L * np.cos(np.deg2rad(50)), -L * np.sin(np.deg2rad(50))],
            ]
        )
    elif SIMULATED_MOVEMENT_DIRECTION == "Vertical_1DOF":
        L = (l1 + l2) * 100
        starting_positions = np.array([L, 0])
        ending_positions = np.array(
            [
                [L * np.cos(np.deg2rad(15)), L * np.sin(np.deg2rad(15))],
                [L * np.cos(np.deg2rad(15)), -L * np.sin(np.deg2rad(15))],
                [L * np.cos(np.deg2rad(25)), L * np.sin(np.deg2rad(25))],
                [L * np.cos(np.deg2rad(25)), -L * np.sin(np.deg2rad(25))],
                [L * np.cos(np.deg2rad(40)), L * np.sin(np.deg2rad(40))],
                [L * np.cos(np.deg2rad(40)), -L * np.sin(np.deg2rad(40))],
                [L * np.cos(np.deg2rad(65)), L * np.sin(np.deg2rad(65))],
                [L * np.cos(np.deg2rad(65)), -L * np.sin(np.deg2rad(65))],
            ]
        )
    elif SIMULATED_MOVEMENT_DIRECTION == "Horizontal_10cm":
        # Investigate the impact of shoulder to target distance on the delta rtpv
        fig = plt.figure(figsize=(6, 8))
        gs = gridspec.GridSpec(3, (number_of_movements), hspace=0.5)

        LED = np.array([32, 42, 52, 62])
        HEIGHT = -25
        plot_titles = np.array(["Close", "Middle", "Far"])
        LED_variations = LED + variation_range[:, np.newaxis]

        for i in range(5):

            start_x = LED_variations[i, :number_of_movements]
            end_x = LED_variations[i, movement_ledlengths:]
            start_positions = np.column_stack(
                (start_x, [HEIGHT] * (number_of_movements))
            )
            end_positions = np.column_stack((end_x, [HEIGHT] * (number_of_movements)))
            starting_positions_list.append(start_positions)
            ending_positions_list.append(end_positions)

        
        for move in range((number_of_movements)):
            # 1st panel : angular velocities 
            ax1 = fig.add_subplot(gs[0, move])
            start = starting_positions_list[2][move]
            end = ending_positions_list[2][move]

            X, Y, states, U = MPC(
                    Duration=MOVEMENT_DURATION,
                    start=start,
                    end=end,
                    num_iter=NUM_ITER,
                    direction="Horizontal",
                    wp=WP,
                    endmass=ENDPOINTMASS,
                    r1=EFFORT_R,
                    r2=SMOOTH_R,
                    opts=OPTS,
                )
            X2, Y2, states2, U2 = MPC(
                Duration=MOVEMENT_DURATION,
                start=end,
                end=start,
                num_iter=NUM_ITER,
                direction="Horizontal",
                wp=WP,
                endmass=ENDPOINTMASS,
                r1=EFFORT_R,
                r2=SMOOTH_R,
                opts=OPTS,
            )
            
            # Convert cartesian position into absolute angular velocity
            # Forward
            h1_dot = np.abs(np.rad2deg(states[2,:]))
            h2_dot = np.abs(np.rad2deg(states[3,:]))
            ax1.plot(time, h1_dot, color="green", label="Shoulder Forward",linestyle="--")
            ax1.plot(time, h2_dot, color="magenta", label="Elbow Forward",linestyle="--")

            # Backward
            h1_dot = np.abs(np.rad2deg(states2[2,:]))
            h2_dot = np.abs(np.rad2deg(states2[3,:]))
            ax1.plot(time, h1_dot, color="green", label="Shoulder Backward")
            ax1.plot(time, h2_dot, color="magenta", label="Elbow Backward")

            if move == 0:
                ax1.set_ylabel("|Angular velocity| [deg/s]")
                ax1.legend(fontsize=6, loc="upper left")
            ax1.set_xlabel("Time [ms]")
            ax1.set_xticks([time[0], time[-1] / 2, time[-1]])
            ax1.set_ylim([0, 120])
            ax1.set_title(plot_titles[move])

            # 2nd panel : Cost contribution
            ax2 = fig.add_subplot(gs[1, move])
            abs_WOT_s = np.trapezoid(EFFORT_R * np.abs(states[4,:]*states[2,:]), x=time)
            abs_WOT_e = np.trapezoid(EFFORT_R * np.abs(states[5,:]*states[3,:]), x=time)
            acc_s =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states[2,:]) / dt, 0, 0.0)**2, x=time)
            acc_e =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states[3,:]) / dt, 0, 0.0)**2, x=time)
            Total_cost = abs_WOT_s + abs_WOT_e + acc_s + acc_e 

            cost_components = [abs_WOT_s, abs_WOT_e, acc_s, acc_e]
            labels = [r'$\int \omega_E|\tau_s \dot\theta_s|dt$',r'$\int \omega_E|\tau_e \dot\theta_e|dt$', r'$\int \omega_S\ddot\theta_s^2 dt$', r'$\int \omega_S\ddot\theta_e^2 dt$']
            colors_bar = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            bar_width = 0.35
            offset = 0.3

            ax2.bar(-offset, cost_components[0], color=colors_bar[0], label=labels[0], width=bar_width)
            bottom = cost_components[0]
            # Add text showing the percentage 
            if cost_components[0]/Total_cost*100 > 5:
                ax2.text(-offset, cost_components[0]/2, f"{cost_components[0]/Total_cost*100:.1f}%", 
                    ha='center', va='center', fontsize=6, color='white')
            for i in range(1, len(cost_components)):
                ax2.bar(-offset, cost_components[i],
                        bottom=bottom,
                        color=colors_bar[i], 
                        label=labels[i], 
                        width=bar_width)
                if cost_components[i]/Total_cost*100 > 5:
                    ax2.text(-offset, bottom + cost_components[i]/2, f"{cost_components[i]/Total_cost*100:.1f}%", 
                            ha='center', va='center', fontsize=6, color='white')
                bottom += cost_components[i]

            ax2.text(-offset, Total_cost+1, f"{Total_cost:.1f}", 
                    ha='center', va='center', fontsize=9, color='black')
            
            # Backward
            abs_WOT_s = np.trapezoid(EFFORT_R * np.abs(states2[4,:]*states2[2,:]), x=time)
            abs_WOT_e = np.trapezoid(EFFORT_R * np.abs(states2[5,:]*states2[3,:]), x=time)
            acc_s =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states2[2,:]) / dt, 0, 0.0)**2, x=time)
            acc_e =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states2[3,:]) / dt, 0, 0.0)**2, x=time)
            Total_cost = abs_WOT_s + abs_WOT_e + acc_s + acc_e 
            cost_components = [abs_WOT_s, abs_WOT_e, acc_s, acc_e]

            ax2.bar(offset, cost_components[0], color=colors_bar[0], label=None, width=bar_width)
            bottom = cost_components[0]
            # Add text showing the percentage 
            if cost_components[0]/Total_cost*100 > 5:
                ax2.text(offset, cost_components[0]/2, f"{cost_components[0]/Total_cost*100:.1f}%", 
                    ha='center', va='center', fontsize=6, color='white')
            for i in range(1, len(cost_components)):
                ax2.bar(offset, cost_components[i], bottom=bottom, color=colors_bar[i], label=None, width=bar_width)
                if cost_components[i]/Total_cost*100 > 5:
                    ax2.text(offset, bottom + cost_components[i]/2, f"{cost_components[i]/Total_cost*100:.1f}%", 
                            ha='center', va='center', fontsize=6, color='white')
                bottom += cost_components[i]
            ax2.text(offset, Total_cost+1, f"{Total_cost:.1f}", 
                    ha='center', va='center', fontsize=9, color='black')
            
            ax2.set_xlim([-0.6,0.6])
            ax2.set_xticks([-offset, offset])
            ax2.set_xticklabels(["forward", "backward"])
            ax2.set_ylim([0, 10])    
            
            ax2.set_title('Cost Contributions')
            if move==0:
                ax2.set_ylabel('Total Cost')
                ax2.legend(loc='upper left',fontsize=6)

        # 3th panel : Elbow contribution
        ax3 = fig.add_subplot(gs[2, :]) 
        HEIGHT = -25
        LEDs = np.array([10, 20])
        num_rows = 40
        Target_pos = LEDs + np.arange(num_rows)[:, np.newaxis]
        ax3.plot(
            np.linspace(-5, 5, 100),
            np.zeros(100),
            color="grey",
            linestyle="--",
        )
        # Color map
        indices = np.linspace(LEDs[0], LEDs[0]+num_rows, num_rows)
        cmap = plt.cm.viridis
        norm = Normalize(vmin=indices.min(), vmax=indices.max())
        colors = cmap(norm(indices))
        
        for i in range(Target_pos.shape[0]):
            start = np.array([Target_pos[i][0], HEIGHT])
            end = np.array([Target_pos[i][1], HEIGHT])

            Xv, Yv, states_v = MPC(Duration=MOVEMENT_DURATION,
                start=start,
                end=end,
                num_iter=NUM_ITER,
                direction="Horizontal",
                wp=WP,
                endmass=ENDPOINTMASS,
                r1 = EFFORT_R,
                r2 = SMOOTH_R,
                opts = OPTS)
            
            Xv2, Yv2, states_v2 = MPC(Duration=MOVEMENT_DURATION,
                start=end,
                end=start,
                num_iter=NUM_ITER,
                direction="Horizontal",
                wp=WP,
                endmass=ENDPOINTMASS,
                r1 = EFFORT_R,
                r2 = SMOOTH_R,
                opts = OPTS)
            

            # Ratio between max elbow and shoulder vel
            ratio = np.mean(np.array([np.max(states_v[3,:]),np.max(states_v2[3,:])]))/np.mean(np.array([np.max(states_v[2,:]),np.max(states_v2[2,:])]))
            vit = np.insert(np.diff(Xv) / dt, 0, 0.0)
            vit2 = np.insert(np.diff(Xv2) / dt, 0, 0.0)
            rtpv =  (np.argmax(np.abs(vit2)) - np.argmax(np.abs(vit)))/ NUM_ITER

            ax3.scatter(ratio, rtpv,6,color=colors[i])
            ax3.set_xlabel("max("+r'$\dot\theta_e$' + ") / max(" + r'$\dot\theta_s$'+ ")")
            ax3.set_ylabel(r'$\Delta$' + " rTPV")
            ax3.set_xlim([0, 2])
            ax3.set_ylim([-0.15, 0.15])
            ax3.set_box_aspect(1)
            ax3.set_title("Horizontal: impact of target positions on directional asymmetries")
        
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax3)
        cbar.set_label("Distance between target and shoulder [cm]") 

        plt.show()

    elif SIMULATED_MOVEMENT_DIRECTION == "Vertical_10cm":
        # Investigate the impact of shoulder to target distance on the delta rtpv
        fig = plt.figure(figsize=(6, 8))
        gs = gridspec.GridSpec(3, (number_of_movements), hspace=0.5)

        LED = np.array([-8.5, 1.5, 11.5, 21.5])
        DEPTH = 50
        plot_titles = np.array(["Low", "Middle", "High"])
        LED_variations = LED + variation_range[:, np.newaxis]

        for i in range(5):

            start_y = LED_variations[i, :number_of_movements]
            end_y = LED_variations[i, movement_ledlengths:]
            start_positions = np.column_stack(
                ([DEPTH] * (number_of_movements), start_y)
            )
            end_positions = np.column_stack(([DEPTH] * (number_of_movements), end_y))
            starting_positions_list.append(start_positions)
            ending_positions_list.append(end_positions)

        
        for move in range((number_of_movements)):
            # 1st panel : angular velocities 
            ax1 = fig.add_subplot(gs[0, move])
            start = starting_positions_list[2][move]
            end = ending_positions_list[2][move]

            X, Y, states = MPC(
                    Duration=MOVEMENT_DURATION,
                    start=start,
                    end=end,
                    num_iter=NUM_ITER,
                    direction="Vertical",
                    wp=WP,
                    endmass=ENDPOINTMASS,
                    r1=EFFORT_R,
                    r2=SMOOTH_R,
                    opts=OPTS,
                )
            X2, Y2, states2 = MPC(
                Duration=MOVEMENT_DURATION,
                start=end,
                end=start,
                num_iter=NUM_ITER,
                direction="Vertical",
                wp=WP,
                endmass=ENDPOINTMASS,
                r1=EFFORT_R,
                r2=SMOOTH_R,
                opts=OPTS,
            )
            
            # Convert cartesian position into absolute angular velocity
            # Forward
            h1_dot = np.abs(np.rad2deg(states[2,:]))
            h2_dot = np.abs(np.rad2deg(states[3,:]))
            ax1.plot(time, h1_dot, color="green", label="Shoulder upward",linestyle="--")
            ax1.plot(time, h2_dot, color="magenta", label="Elbow upward",linestyle="--")

            # Backward
            h1_dot = np.abs(np.rad2deg(states2[2,:]))
            h2_dot = np.abs(np.rad2deg(states2[3,:]))
            ax1.plot(time, h1_dot, color="green", label="Shoulder downward")
            ax1.plot(time, h2_dot, color="magenta", label="Elbow downward")

            if move == 0:
                ax1.set_ylabel("|Angular velocity| [deg/s]")
                ax1.legend(fontsize=6, loc="upper left")
            ax1.set_xlabel("Time [ms]")
            ax1.set_xticks([time[0], time[-1] / 2, time[-1]])
            ax1.set_ylim([0, 60])
            ax1.set_title(plot_titles[move])

            # 2nd panel : Cost contribution
            ax2 = fig.add_subplot(gs[1, move])
            abs_WOT_s = np.trapezoid(EFFORT_R * np.abs(states[4,:]*states[2,:]), x=time)
            abs_WOT_e = np.trapezoid(EFFORT_R * np.abs(states[5,:]*states[3,:]), x=time)
            acc_s =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states[2,:]) / dt, 0, 0.0)**2, x=time)
            acc_e =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states[3,:]) / dt, 0, 0.0)**2, x=time)
            Total_cost = abs_WOT_s + abs_WOT_e + acc_s + acc_e 

            cost_components = [abs_WOT_s, abs_WOT_e, acc_s, acc_e]
            labels = [r'$\int \omega_E|\tau_s \dot\theta_s|dt$',r'$\int \omega_E|\tau_e \dot\theta_e|dt$', r'$\int \omega_S\ddot\theta_s^2 dt$', r'$\int \omega_S\ddot\theta_e^2 dt$']
            colors_bar = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            bar_width = 0.35
            offset = 0.3

            ax2.bar(-offset, cost_components[0], color=colors_bar[0], label=labels[0], width=bar_width)
            bottom = cost_components[0]
            # Add text showing the percentage 
            if cost_components[0]/Total_cost*100 > 5:
                ax2.text(-offset, cost_components[0]/2, f"{cost_components[0]/Total_cost*100:.1f}%", 
                    ha='center', va='center', fontsize=6, color='white')
            for i in range(1, len(cost_components)):
                ax2.bar(-offset, cost_components[i],
                        bottom=bottom,
                        color=colors_bar[i], 
                        label=labels[i], 
                        width=bar_width)
                if cost_components[i]/Total_cost*100 > 5:
                    ax2.text(-offset, bottom + cost_components[i]/2, f"{cost_components[i]/Total_cost*100:.1f}%", 
                            ha='center', va='center', fontsize=6, color='white')
                bottom += cost_components[i]

            ax2.text(-offset, Total_cost+1, f"{Total_cost:.1f}", 
                    ha='center', va='center', fontsize=9, color='black')
            
            # Backward
            abs_WOT_s = np.trapezoid(EFFORT_R * np.abs(states2[4,:]*states2[2,:]), x=time)
            abs_WOT_e = np.trapezoid(EFFORT_R * np.abs(states2[5,:]*states2[3,:]), x=time)
            acc_s =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states2[2,:]) / dt, 0, 0.0)**2, x=time)
            acc_e =  np.trapezoid(SMOOTH_R * np.insert(np.diff(states2[3,:]) / dt, 0, 0.0)**2, x=time)
            Total_cost = abs_WOT_s + abs_WOT_e + acc_s + acc_e 
            cost_components = [abs_WOT_s, abs_WOT_e, acc_s, acc_e]

            ax2.bar(offset, cost_components[0], color=colors_bar[0], label=None, width=bar_width)
            bottom = cost_components[0]
            # Add text showing the percentage 
            if cost_components[0]/Total_cost*100 > 5:
                ax2.text(offset, cost_components[0]/2, f"{cost_components[0]/Total_cost*100:.1f}%", 
                    ha='center', va='center', fontsize=6, color='white')
            for i in range(1, len(cost_components)):
                ax2.bar(offset, cost_components[i], bottom=bottom, color=colors_bar[i], label=None, width=bar_width)
                if cost_components[i]/Total_cost*100 > 5:
                    ax2.text(offset, bottom + cost_components[i]/2, f"{cost_components[i]/Total_cost*100:.1f}%", 
                            ha='center', va='center', fontsize=6, color='white')
                bottom += cost_components[i]
            ax2.text(offset, Total_cost+1, f"{Total_cost:.1f}", 
                    ha='center', va='center', fontsize=9, color='black')
            
            ax2.set_xlim([-0.6,0.6])
            ax2.set_xticks([-offset, offset])
            ax2.set_xticklabels(["upward", "downward"])
            ax2.set_ylim([0, 5])    
            
            ax2.set_title('Cost Contributions')
            if move==0:
                ax2.set_ylabel('Total Cost')
                ax2.legend(loc='upper left',fontsize=6)

        # 3th panel : Elbow contribution
        ax3 = fig.add_subplot(gs[2, :]) 
        DEPTH = 50
        LEDs = np.array([-20, -10])
        num_rows = 40
        Target_pos = LEDs + np.arange(num_rows)[:, np.newaxis]
        ax3.plot(
            np.linspace(-5, 5, 100),
            np.zeros(100),
            color="grey",
            linestyle="--",
        )
        # Color map
        indices = np.linspace(LEDs[0], LEDs[0]+num_rows, num_rows)
        cmap = plt.cm.viridis
        norm = Normalize(vmin=indices.min(), vmax=indices.max())
        colors = cmap(norm(indices))
        
        for i in range(Target_pos.shape[0]):
            start = np.array([DEPTH, Target_pos[i][0]])
            end = np.array([DEPTH, Target_pos[i][1]])

            Xv, Yv, states_v = MPC(Duration=MOVEMENT_DURATION,
                start=start,
                end=end,
                num_iter=NUM_ITER,
                direction="Vertical",
                wp=WP,
                endmass=ENDPOINTMASS,
                r1 = EFFORT_R,
                r2 = SMOOTH_R,
                opts = OPTS)
            
            Xv2, Yv2, states_v2 = MPC(Duration=MOVEMENT_DURATION,
                start=end,
                end=start,
                num_iter=NUM_ITER,
                direction="Vertical",
                wp=WP,
                endmass=ENDPOINTMASS,
                r1 = EFFORT_R,
                r2 = SMOOTH_R,
                opts = OPTS)
            

            # Ratio between max elbow and shoulder vel
            ratio = np.mean(np.array([np.max(states_v[3,:]),np.max(states_v2[3,:])]))/np.mean(np.array([np.max(states_v[2,:]),np.max(states_v2[2,:])]))
            vit = np.insert(np.diff(Yv) / dt, 0, 0.0)
            vit2 = np.insert(np.diff(Yv2) / dt, 0, 0.0)
            rtpv =  (np.argmax(np.abs(vit2)) - np.argmax(np.abs(vit)))/ NUM_ITER

            ax3.scatter(ratio, rtpv,6,color=colors[i])
            ax3.set_xlabel("max("+r'$\dot\theta_e$' + ") / max(" + r'$\dot\theta_s$'+ ")")
            ax3.set_ylabel(r'$\Delta$' + " rTPV")
            ax3.set_xlim([0, 2])
            ax3.set_ylim([-0.15, 0.15])
            ax3.set_box_aspect(1)
            ax3.set_title("Vertical: impact of target positions on directional asymmetries")
        
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax3)
        cbar.set_label("Target height wrt shoulder [cm]") 

        plt.show()

    if SIMULATED_MOVEMENT_DIRECTION in ["Vertical", "Horizontal"]:
        fig = plt.figure(figsize=(6, 8))
        gs = gridspec.GridSpec(3, (number_of_movements), hspace=0.5)

        dotcolor = np.array(["#25d17b99", "#4378d585", "#d565b9b4"])

        MOVEMENT_DURATION_pos = MD_data_pos.iloc[0] * (1 + ADDITIONAL_MOVEMENT_DURATION_FACTOR) # in seconds
        MOVEMENT_DURATION_neg = MD_data_neg.iloc[0] * (1 + ADDITIONAL_MOVEMENT_DURATION_FACTOR) # in seconds

        NUM_ITER_pos = int(MOVEMENT_DURATION_pos * 100 * 2)
        NUM_ITER_neg = int(MOVEMENT_DURATION_neg * 100 * 2)
        dt_pos = MOVEMENT_DURATION_pos / NUM_ITER_pos
        dt_neg = MOVEMENT_DURATION_neg / NUM_ITER_neg
        time_pos = np.linspace(0, MOVEMENT_DURATION_pos * 1000, NUM_ITER_pos+1)
        time_neg = np.linspace(0, MOVEMENT_DURATION_neg * 1000, NUM_ITER_neg+1)
        
        for move in range((number_of_movements)):

            ax1 = fig.add_subplot(gs[0, move])
            ax2 = fig.add_subplot(gs[1, move])
            ax3 = fig.add_subplot(gs[2, move])

            start = starting_positions_list[2][move]
            end = ending_positions_list[2][move]
            ax1.scatter(end[0], end[1], marker="s", color="grey", s=50)
            ax1.scatter(start[0], start[1], marker="s", color="grey", s=50)
            delete_axis(ax1)
            ax1.set_aspect("equal")

            if SIMULATED_MOVEMENT_DIRECTION == "Horizontal":
                ax1.set_xlim([0, 65])
                ax1.set_ylim([-45, 25])
                """  ax1.set_xlim([30, 65])
                ax1.set_ylim([-30, -20])
                ax1.set_yticks([-25])
                ax1.set_xticks([30, 40, 50, 60]) """
            else:
                ax1.set_xlim([0, 65])
                ax1.set_ylim([-45, 25])

            if not CONSTANT_inertia:
                X, Y, states, U = MPC(
                    Duration=MOVEMENT_DURATION_pos,
                    start=start,
                    end=end,
                    num_iter=NUM_ITER_pos,
                    direction=SIMULATED_MOVEMENT_DIRECTION,
                    wp=WP,
                    endmass=ENDPOINTMASS,
                    r1=EFFORT_R,
                    r2=SMOOTH_R,
                    opts=OPTS,
                )
                X2, Y2, states2, U2 = MPC(
                    Duration=MOVEMENT_DURATION_neg,
                    start=end,
                    end=start,
                    num_iter=NUM_ITER_neg,
                    direction=SIMULATED_MOVEMENT_DIRECTION,
                    wp=WP,
                    endmass=ENDPOINTMASS,
                    r1=EFFORT_R,
                    r2=SMOOTH_R,
                    opts=OPTS,
                )
            else: #Constant inertia 
                m = 0.8 if ACTIVATE_Gravity else 0.4
                a4 = m * (l1 * l1 + l2 * l2)
                a5 = m * (l1 * l2)
                a6 = m * (l2 * l2)
                start_0 = starting_positions_list[2][0]
                start_angles = compute_angles_from_cartesian(start_0[0], start_0[1])
                cos_e = np.cos(start_angles[1]) # initial elbow angle
                inertia_cst = np.array([[a1+a4+2*(a2+a5)*cos_e, a3+a6+(a2+a5)*cos_e],
                                    [a3+a6+(a2+a5)*cos_e, a3+a6]])
                X, Y, states, U = MPC(
                    Duration=MOVEMENT_DURATION_pos,
                    start=start,
                    end=end,
                    num_iter=NUM_ITER_pos,
                    direction=SIMULATED_MOVEMENT_DIRECTION,
                    wp=WP,
                    endmass=ENDPOINTMASS,
                    inertia=inertia_cst,
                    r1=EFFORT_R,
                    r2=SMOOTH_R,
                    opts=OPTS,
                )
                X2, Y2, states2, U2 = MPC(
                    Duration=MOVEMENT_DURATION_neg,
                    start=end,
                    end=start,
                    num_iter=NUM_ITER_neg,
                    direction=SIMULATED_MOVEMENT_DIRECTION,
                    wp=WP,
                    endmass=ENDPOINTMASS,
                    inertia=inertia_cst,
                    r1=EFFORT_R,
                    r2=SMOOTH_R,
                    opts=OPTS,
                )
                

            if SIMULATED_MOVEMENT_DIRECTION == "Horizontal":
                ax1.plot(X, Y, color="black", label="Outward", linestyle="--")
                ax1.plot(X2, Y2, color="green", label="Inward")
                ax1.legend(fontsize=6, loc="upper left")
            else:
                ax1.plot(X, Y, color="black", label="Upward", linestyle="--")
                ax1.plot(X2, Y2, color="green", label="Downward")
                ax1.legend(fontsize=6, loc="upper left")

            # Ajouter le bras sur le plot
            Elbow_start = np.array([l1*np.cos(states[0,0]), l1*np.sin(states[0,0])])*100
            Elbow_end = np.array([l1*np.cos(states[0,-1]), l1*np.sin(states[0,-1])])*100
            forearm = ax1.plot(np.array([0,Elbow_start[0]]),np.array([0,Elbow_start[1]]),color='black')
            arm = ax1.plot(np.array([Elbow_start[0],X[0]]),np.array([Elbow_start[1],Y[0]]),color='black')
            forearm[0].set_clip_on(False)
            arm[0].set_clip_on(False)

            if move == 0:
                ax2.set_ylabel("Hand velocity [m/s]")
            ax2.set_xlabel("Movement duration [%]")
            time = np.linspace(0, 100, NUM_ITER_pos+1)
            ax2.set_xticks([time[0], time[-1] / 2, time[-1]])
            ax2.set_xticklabels = [0, 50, 100]
            ax2.set_ylim([0, plotting_max_vel])

            vit = (
                np.insert(np.diff(X) / dt_pos, 0, 0.0)
                if SIMULATED_MOVEMENT_DIRECTION == "Horizontal"
                else np.insert(np.diff(Y) / dt_pos, 0, 0.0)
            )
            
            ax2.plot(
                time,
                vit / 100,
                color="black",
                label=(
                    "Outward"
                    if SIMULATED_MOVEMENT_DIRECTION == "Horizontal"
                    else "Upward"
                ),
                linewidth=2,
                linestyle="--",
            )

            vit2 = (
                -np.insert(np.diff(X2) / dt_neg, 0, 0.0)
                if SIMULATED_MOVEMENT_DIRECTION == "Horizontal"
                else -np.insert(np.diff(Y2) / dt_neg, 0, 0.0)
            )

            rtpv = np.argmax(np.abs(vit)) / len(vit)
            rtpv2 = np.argmax(np.abs(vit2)) / len(vit2)

            # Vertical line at the time of peak velocity for forward and backward movements going from 0 to peak velocity value
            ax2.plot([time[np.argmax(np.abs(vit))], time[np.argmax(np.abs(vit))]], [0 , np.max(np.abs(vit/100))], color="black", linestyle="--", linewidth=2)
            time = np.linspace(0, 100, NUM_ITER_neg+1)
            ax2.plot([time[np.argmax(np.abs(vit2))], time[np.argmax(np.abs(vit2))]], [0 , np.max(np.abs(vit2/100))], color="black", linewidth=2)

            delta_rtpv = rtpv2 - rtpv
            rtpv_values[move] = delta_rtpv;
            #ax3.scatter(move, delta_rtpv, color=dotcolor[move], s=30)
            ax2.plot(
                time,
                vit2 / 100,
                color="black",
                label=(
                    "Inward"
                    if SIMULATED_MOVEMENT_DIRECTION == "Horizontal"
                    else "Downward"
                ),
                linewidth=2,
            )
            ax2.legend(fontsize=6)
            ax2.set_title("delta rTPV = " + str(round(delta_rtpv,4)))

            ax3.set_ylabel('Joint angular velocity [rad/s]')
            ax3.set_xlabel("Movement duration [%]")
            time = np.linspace(0, 100, NUM_ITER_pos+1)
            ax3.set_xticks([time[0], time[-1] / 2, time[-1]])
            ax3.set_xticklabels = [0, 50, 100]
            ax3.set_ylim([0,2])

            ax3.plot(
                time,
                states[2],
                color="black",
                label=(
                    "Outward"
                    if SIMULATED_MOVEMENT_DIRECTION == "Horizontal"
                    else "Upward"
                ),
                linewidth=2,
                linestyle="--",
            )
            ax3.plot(
                time,
                abs(states[3]),
                color="grey",
                label=(
                    "Outward"
                    if SIMULATED_MOVEMENT_DIRECTION == "Horizontal"
                    else "Upward"
                ),
                linewidth=2,
                linestyle="--",
            )
            #ax3.set_ylabel(r"$\Delta$" + " rTPV")
            #ax3.set_ylim(-0.05, 0.2)
            #ax3.set_yticks([-0.05, 0, 0.05, 0.1, 0.15, 0.2])
            #ax3.set_xticks(range(number_of_movements))
            #ax3.set_xticklabels(['Close', 'Middle','Far'])
            #ax3.grid()
            #ax3.set_title('Omega effort = ' + str(EFFORT_R) + ', Gravity = ' + (str(1)+'G') if str(ACTIVATE_Gravity) == 'True' else str(0) + 'G')
            # ax3.plot(
            #     time,
            #     abs(states[2,:]*states[4,:]),
            #     color="blue",
            #     label=("Absolute WOT shoulder"),
            #     linewidth=2,
            # )
            # ax3.plot(
            #     time,
            #     abs(states[3,:]*states[5,:]),
            #     color="red",
            #     label=("Absolute WOT elbow"),
            #     linewidth=2,
            # )
            # ax3.plot(
            #     time,
            #     abs(states2[2,:]*states2[4,:]),
            #     color="blue",
            #     label=("Absolute WOT shoulder"),
            #     linewidth=2,
            #     linestyle="--",
            # )
            # ax3.plot(
            #     time,
            #     abs(states2[3,:]*states2[5,:]),
            #     color="red",
            #     label=("Absolute WOT elbow"),
            #     linewidth=2,
            #     linestyle="--",
            # )
            # ax3.plot(
            #     np.linspace(0, number_of_movements - 1, 10),
            #     [0] * 10,
            #     color="grey",
            #     linestyle="--",
            # )
            """ ax3.plot(
                time[0:-1],
                U[0]**2,
                color="blue",
                label=("shoulder"),
                linewidth=2,
            )
            ax3.plot(
                time[0:-1],
                U[1]**2,
                color="red",
                label=("elbow"),
                linewidth=2,
            )
            ax3.plot(
                time[0:-1],
                U2[0]**2,
                color="blue",
                label=("shoulder"),
                linewidth=2,
                linestyle="--",
            )
            ax3.plot(
                time[0:-1],
                U2[1]**2,
                color="red",
                label=("elbow"),
                linewidth=2,
                linestyle="--",
            )
            ax3.set_ylabel("Command u^2")
            ax3.set_ylim(0, 200)
            ax3.set_yticks([0, 200])
            ax3.legend(fontsize=6, loc="best") """
            """ ax3.set_ylabel("Absolute WOT")
            ax3.set_ylim(0, 5)
            ax3.set_yticks([0, 5])
            ax3.legend(fontsize=6, loc="upper right") """

        print(rtpv_values)
        plt.savefig(FILENAME, dpi=200)
        plt.show()