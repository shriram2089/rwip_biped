import mujoco
import mujoco.viewer
import numpy as np
import scipy.linalg
import time

# --- SETUP ---
xml_path = "rwip_basic.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# Define Equilibrium (Upright)
qpos0 = np.zeros(model.nq)
qvel0 = np.zeros(model.nv)
data.qpos = qpos0
data.qvel = qvel0
data.ctrl = np.zeros(model.nu)
mujoco.mj_forward(model, data)

# --- LINEARIZATION (Using Euler Trick) ---
n_state = 2 * model.nv
n_ctrl = model.nu # This is now 2 (Wheel, Knee)
A = np.zeros((n_state, n_state))
B = np.zeros((n_state, n_ctrl))
epsilon = 1e-6

# Switch to Euler for A/B calculation
original_integrator = model.opt.integrator
model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER

print(f"Computing dynamics for {n_ctrl} actuators...")
mujoco.mjd_transitionFD(model, data, epsilon, True, A, B, None, None)

# Switch back to RK4 for simulation
model.opt.integrator = original_integrator

# --- LQR DESIGN ---
Q = np.eye(n_state)
R = np.eye(n_ctrl)

# -- TUNING --
# 1. State Costs (What to correct)
# Pivot Angle (Index 0): CRITICAL. If this is non-zero, we fall.
Q[0,0] = 5000.0  
# Knee Angle (Index 1): High cost to keep leg straight.
Q[1,1] = 1000.0
# Wheel Angle (Index 2): Zero cost. Wheel can spin to any angle.
Q[2,2] = 0.0

# 2. Velocity Costs (Damping)
Q[3,3] = 100.0   # Pivot velocity
Q[4,4] = 100.0   # Knee velocity
Q[5,5] = 1.0     # Wheel velocity (let it spin fast if needed)

# 3. Control Costs (Effort)
# Index 0 is Wheel Torque (defined first in XML)
R[0,0] = 0.1     # Cheap to use wheel
# Index 1 is Knee Torque
R[1,1] = 10.0    # Expensive to use knee (try to hold it rigid)

# Solve LQR
try:
    P = scipy.linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    print("LQR Solved.")
except Exception as e:
    print("LQR Failed (System might be uncontrollable):", e)
    exit()

# --- SIMULATION ---
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Initial Disturbance
    data.qpos[0] = 0.05 # Tilt the whole robot by 0.05 rad
    
    while viewer.is_running():
        # State Error
        state = np.concatenate([data.qpos - qpos0, data.qvel - qvel0])

        # Control Law
        # u will be a vector of size 2: [Wheel_Torque, Knee_Torque]
        u = -K @ state
        
        data.ctrl[:] = u
        
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)