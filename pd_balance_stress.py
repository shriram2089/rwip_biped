import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. TUNING KNOBS
# =========================================================
XML_FILE = "rwip_v2.xml" 

# -- Controller Gains --
# Knee: Needs to be ROCK SOLID (High Stiffness)
KNEE_KP = 800.0   
KNEE_KD = 50.0    

# Balance: Responds to tilt
BALANCE_KP = 20.0  
BALANCE_KD = 2.0   

TARGET_PITCH = 0.0 

# -- DISTURBANCE SETTINGS --
# Continuous Noise: Random torque added every step (Simulates wind/motor jitter)
NOISE_MAGNITUDE = 15.0  # +/- 15 Nm of random fighting force

# Periodic Kick: Every 3 seconds, give it a HUGE shove
KICK_INTERVAL = 3.0
KICK_FORCE = 80.0       # Nm (A massive instantaneous shove)

# =========================================================
# 2. SETUP
# =========================================================
model = mujoco.MjModel.from_xml_path(XML_FILE)
data = mujoco.MjData(model)

ankle_id = model.joint("ankle_joint").id
knee_id  = model.joint("knee_joint").id
wheel_id = model.joint("wheel_joint").id

knee_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_actuator")
wheel_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_actuator")

# Timers
last_print_time = 0
last_kick_time = time.time()
print_interval = 0.1

print(f"{'TIME':<8} | {'PITCH':<8} | {'NOISE':<8} | {'WHEEL_TRQ':<10} | {'STATUS'}")
print("-" * 65)

# =========================================================
# 3. MAIN LOOP
# =========================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    mujoco.mj_resetData(model, data)
    data.qvel[model.jnt_dofadr[ankle_id]] = 0.1 # Small start kick

    while viewer.is_running():
        step_start = time.time()
        current_time = data.time

        # --- SENSORS ---
        pitch_rad = data.qpos[model.jnt_qposadr[ankle_id]]
        pitch_vel = data.qvel[model.jnt_dofadr[ankle_id]]
        
        knee_rad = data.qpos[model.jnt_qposadr[knee_id]]
        knee_vel = data.qvel[model.jnt_dofadr[knee_id]]

        # --- CONTROLLERS ---
        
        # 1. Knee (Welder)
        knee_torque = (-KNEE_KP * knee_rad) - (KNEE_KD * knee_vel)

        # 2. Balance (PID)
        error = pitch_rad - TARGET_PITCH
        base_torque = (BALANCE_KP * error) + (BALANCE_KD * pitch_vel)

        # --- ADD DISTURBANCE ---
        
        # A. Continuous Noise
        # Generate random value between -15 and +15
        noise = np.random.uniform(-NOISE_MAGNITUDE, NOISE_MAGNITUDE)
        
        # B. Periodic "Mega Kick"
        status = "Stable"
        kick = 0.0
        if time.time() - last_kick_time > KICK_INTERVAL:
            # Kick in random direction
            kick = np.random.choice([-KICK_FORCE, KICK_FORCE])
            last_kick_time = time.time()
            status = "!!! KICK !!!"

        # Combine everything
        total_wheel_torque = base_torque + noise + kick

        # --- APPLY ---
        data.ctrl[knee_actuator_id] = knee_torque
        data.ctrl[wheel_actuator_id] = total_wheel_torque

        # --- DEBUG PRINTS ---
        if current_time - last_print_time > print_interval:
            p_deg = np.degrees(pitch_rad)
            print(f"{current_time:8.2f} | {p_deg:8.3f} | {noise:8.1f} | {total_wheel_torque:10.1f} | {status}")
            last_print_time = current_time

        # --- STEP ---
        mujoco.mj_step(model, data)
        viewer.sync()

        # Timing
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)