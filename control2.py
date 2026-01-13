import mujoco
import mujoco.viewer
import numpy as np
from scipy.linalg import solve_continuous_are

# -----------------------------
# Physical parameters (match model)
# -----------------------------
m = 0.5       # pendulum mass (kg)
l = 0.3       # COM distance (m)
g = 9.81
Ip = m * l**2 # pendulum inertia about pivot
Iw = 0.002    # reaction wheel inertia

# -----------------------------
# Linearized system matrices
# -----------------------------
A = np.array([
    [0, 1, 0, 0],
    [m * g * l / Ip, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 0, 0]
])

B = np.array([
    [0],
    [-1 / Ip],
    [0],
    [1 / Iw]
])

# -----------------------------
# LQR weights
# -----------------------------
Q = np.diag([100.0, 10.0, 1.0, 0.1])
R = np.array([[0.01]])

# -----------------------------
# Solve CARE
# -----------------------------
P = solve_continuous_are(A, B, Q, R)
K = np.linalg.inv(R) @ B.T @ P

print("LQR Gain K:", K)

# -----------------------------
# Load MuJoCo model
# -----------------------------
model = mujoco.MjModel.from_xml_path("reaction_wheel_pendulum.xml")
data = mujoco.MjData(model)

# Joint indices
pendulum_joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_hinge"
)
wheel_joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_joint"
)

# Small initial disturbance
data.qpos[pendulum_joint] = 0.1  # radians (~6 deg)

# -----------------------------
# Simulation loop
# -----------------------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # State vector
        theta = data.qpos[pendulum_joint]
        theta_dot = data.qvel[pendulum_joint]
        phi = data.qpos[wheel_joint]
        phi_dot = data.qvel[wheel_joint]

        x = np.array([theta, theta_dot, phi, phi_dot])

        # LQR control
        u = -K @ x
        u = np.clip(u, -5.0, 5.0)

        data.ctrl[0] = u

        mujoco.mj_step(model, data)
        viewer.sync()
