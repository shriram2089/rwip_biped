import mujoco
import mujoco.viewer
import numpy as np
import scipy.linalg
import time

# --- 1. DEFINE SYSTEM PHYSICS (Must match XML) ---
# We calculate the matrices A and B analytically here to let you tune Q/R in Python.
g = 9.81

# Lower Leg
m1, l1, d1, I1 = 1.0, 0.5, 0.235, 0.02
# Upper Leg
m2, l2, d2, I2 = 1.0, 0.5, 0.25, 0.02
# Wheel
mw, r_w = 3.0, 0.15
Iw = 0.5 * mw * r_w**2 # 0.03375

# Damping (Matches XML)
b_ankle, b_knee, b_wheel = 0.05, 0.05, 0.01

# --- 2. CALCULATE DYNAMICS MATRICES ---
# Inertial Constants
J1 = I1 + m1*d1**2 + (m2 + mw)*l1**2
J2 = I2 + m2*d2**2 + mw*l2**2
J3 = Iw
mu = l1 * (m2*d2 + mw*l2)

# Mass Matrix (at q=0)
M = np.array([
    [J1 + J2 + J3 + 2*mu,  J2 + J3 + mu,  J3],
    [J2 + J3 + mu,         J2 + J3,       J3],
    [J3,                   J3,            J3]
])

# Gravity Stiffness Matrix dG/dq (at q=0)
# This represents how fast gravity pulls it down.
G_jac = np.zeros((3,3))
G_jac[0,0] = -g * ((m1*d1 + m2*l1 + mw*l1) + (m2*d2 + mw*l2)) # dG1/dq1
G_jac[0,1] = -g * (m2*d2 + mw*l2)                             # dG1/dq2
G_jac[1,0] = -g * (m2*d2 + mw*l2)                             # dG2/dq1
G_jac[1,1] = -g * (m2*d2 + mw*l2)                             # dG2/dq2

# Damping Matrix
D = np.diag([b_ankle, b_knee, b_wheel])

# Actuator Map (Which rows have motors?)
# 0: Ankle (Passive), 1: Knee, 2: Wheel
S = np.array([
    [0, 0],
    [1, 0],
    [0, 1]
])

# --- 3. CONSTRUCT STATE SPACE (A, B) ---
# x = [q, dq]
# dx = Ax + Bu
Minv = np.linalg.inv(M)

n = 3
A = np.zeros((2*n, 2*n))
A[:n, n:] = np.eye(n)             # Top right is Identity
A[n:, :n] = -Minv @ G_jac         # Bottom left is Position Stiffness
A[n:, n:] = -Minv @ D             # Bottom right is Damping

B = np.zeros((2*n, 2))
B[n:, :] = Minv @ S

# --- 4. TUNE LQR (THE CONTROL KNOBS) ---
# Q: State Cost [Ankle, Knee, Wheel,  dAnkle, dKnee, dWheel]
# R: Motor Cost [Knee, Wheel]

# UPDATED TUNING:
# 1. Reduced Ankle cost (5000 -> 500) to stop panic.
# 2. Increased Wheel cost (0.1 -> 1.0) to reduce torque spikes.
Q = np.diag([500.0, 100.0, 0.01,  10.0, 10.0, 0.1])
R = np.diag([20.0, 1.0])

# Solve Riccati Equation
P = scipy.linalg.solve_continuous_are(A, B, Q, R)
K = np.linalg.inv(R) @ B.T @ P

print("Calculated Gains (K):")
print(K)
print("-" * 30)

# --- 5. RUN SIMULATION ---
xml_path = "rwip_basic.xml" 
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
mujoco.mj_resetData(model, data)

qpos_target = np.zeros(model.nq)
qvel_target = np.zeros(model.nv)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Gentle start: 0.02 rad tilt (approx 1 degree)
    data.qpos[0] = 0.02
    
    start_time = time.time()
    while viewer.is_running():
        # Get State
        state = np.concatenate([data.qpos - qpos_target, data.qvel - qvel_target])
        
        # Calculate Control
        u = -K @ state
        
        # Assign to Actuators (Check your XML order!)
        # XML: [Wheel, Knee] -> Python: u is [Knee, Wheel]
        wheel_torque = u[1]
        knee_torque = u[0]
        
        # Clip manually just to be safe in Python too
        wheel_torque = np.clip(wheel_torque, -100, 100)
        knee_torque = np.clip(knee_torque, -100, 100)

        data.ctrl[0] = wheel_torque
        data.ctrl[1] = knee_torque
        
        # Step
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)