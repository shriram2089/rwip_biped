import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. SETUP
# =========================================================
XML_FILE = "rwip_v2.xml" 

# Stiffness (Keep High)
KNEE_KP = 800.0   
KNEE_KD = 50.0    

# Balance Gains (Tuned)
BALANCE_KP = 60.0   # Slightly higher stiffness for tracking
BALANCE_KD = 10.0   

# =========================================================
# 2. INIT
# =========================================================
model = mujoco.MjModel.from_xml_path(XML_FILE)
data = mujoco.MjData(model)

ankle_id = model.joint("ankle_joint").id
knee_id  = model.joint("knee_joint").id
wheel_id = model.joint("wheel_joint").id

knee_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_actuator")
wheel_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_actuator")

# Timers
print_interval = 0.1
last_print_time = 0
start_time = time.time()

print(f"{'TIME':<8} | {'TARGET':<8} | {'ACTUAL':<8} | {'ERROR':<8} | {'TRQ'}")
print("-" * 60)

# =========================================================
# 3. LOOP
# =========================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    mujoco.mj_resetData(model, data)
    
    while viewer.is_running():
        step_start = time.time()
        sim_time = data.time

        # --- GENERATE TRAJECTORY (The "Dance") ---
        # Sine wave: Amplitude 15 degrees, Speed 2.0 rad/s
        target_deg = 15.0 * np.sin(2.0 * sim_time)
        target_rad = np.radians(target_deg)

        # 2. Target Velocity (The Derivative of Sine is Cosine)
        # d/dt( A*sin(w*t) ) = A*w*cos(w*t)
        # This tells the motor: "The target is moving, so YOU should move too!"
        target_vel_deg = 15.0 * 2.0 * np.cos(2.0 * sim_time)
        target_vel_rad = np.radians(target_vel_deg)

        # --- SENSORS ---
        pitch_rad = data.qpos[model.jnt_qposadr[ankle_id]]
        pitch_vel = data.qvel[model.jnt_dofadr[ankle_id]]
        knee_rad = data.qpos[model.jnt_qposadr[knee_id]]
        knee_vel = data.qvel[model.jnt_dofadr[knee_id]]

        # --- CONTROL ---
        
        # 1. Knee (Lock)
        knee_torque = (-KNEE_KP * knee_rad) - (KNEE_KD * knee_vel)

        # 2. Balance (Full PID with Feed-Forward)
        error = pitch_rad - target_rad
        error_vel = pitch_vel - target_vel_rad  # <--- MAGIC FIX

        # We now damp the ERROR, not the VELOCITY.
        # This removes the "drag" feeling when tracking moving targets.
        wheel_torque = (BALANCE_KP * error) + (BALANCE_KD * error_vel)
        
        
        # --- APPLY ---
        data.ctrl[knee_actuator_id] = knee_torque
        data.ctrl[wheel_actuator_id] = wheel_torque

        # --- PRINT ---
        if sim_time - last_print_time > print_interval:
            act_deg = np.degrees(pitch_rad)
            err_deg = act_deg - target_deg
            print(f"{sim_time:8.2f} | {target_deg:8.1f} | {act_deg:8.1f} | {err_deg:8.1f} | {wheel_torque:6.1f}")
            last_print_time = sim_time

        mujoco.mj_step(model, data)
        viewer.sync()
        
        # Sync time
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)