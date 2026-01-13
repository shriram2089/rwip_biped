import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. SETUP & TUNING
# =========================================================
XML_FILE = "rwip_v2.xml" 

# -- Knee Controller (Stiffness) --
KNEE_KP = 800.0   # Was 200. Needs to be rock solid.
KNEE_KD = 50.0    # Was 10. Damping to prevent jitter.

# -- Balance Controller --
# Since the body will now be stiffer, these might feel stronger.
# Keep them as is for now, or slightly reduce if it shakes.
BALANCE_KP = 20.0
BALANCE_KD = 2.0

TARGET_PITCH = 0.0 

# =========================================================
# 2. INIT
# =========================================================
model = mujoco.MjModel.from_xml_path(XML_FILE)
data = mujoco.MjData(model)

# Get IDs
ankle_id = model.joint("ankle_joint").id
knee_id  = model.joint("knee_joint").id
wheel_id = model.joint("wheel_joint").id

knee_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_actuator")
wheel_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_actuator")

# Debug Timer
last_print_time = 0
print_interval = 0.1 # Print every 0.1 seconds

print(f"{'TIME':<8} | {'PITCH (Deg)':<12} {'PITCH_VEL':<10} | {'WHEEL_TRQ':<10} | {'KNEE (Deg)':<10} {'KNEE_TRQ':<10}")
print("-" * 75)

# =========================================================
# 3. LOOP
# =========================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    mujoco.mj_resetData(model, data)
    
    # Optional: Small kick to test stability
    data.qvel[model.jnt_dofadr[ankle_id]] = 0.5

    while viewer.is_running():
        step_start = time.time()

        # --- SENSORS ---
        # Ankle (Main Balance Sensor)
        pitch_rad = data.qpos[model.jnt_qposadr[ankle_id]]
        pitch_vel = data.qvel[model.jnt_dofadr[ankle_id]]
        
        # Knee (Secondary Sensor)
        knee_rad = data.qpos[model.jnt_qposadr[knee_id]]
        knee_vel = data.qvel[model.jnt_dofadr[knee_id]]

        # --- CONTROL ---
        
        # 1. Knee PD (Keep straight)
        knee_torque = (-KNEE_KP * knee_rad) - (KNEE_KD * knee_vel)

        # 2. Balance PD (Reaction Wheel)
        error = pitch_rad - TARGET_PITCH
        wheel_torque = (BALANCE_KP * error) + (BALANCE_KD * pitch_vel)

        # --- APPLY ---
        data.ctrl[knee_actuator_id] = knee_torque
        data.ctrl[wheel_actuator_id] = wheel_torque

        # --- DEBUG PRINTS ---
        # We check system time vs last print time to avoid console flooding
        current_sim_time = data.time
        if current_sim_time - last_print_time > print_interval:
            
            # Convert to degrees for easier reading
            p_deg = np.degrees(pitch_rad)
            k_deg = np.degrees(knee_rad)

            # Print formatted columns
            print(f"{current_sim_time:8.2f} | {p_deg:12.3f} {pitch_vel:10.3f} | {wheel_torque:10.3f} | {k_deg:10.3f} {knee_torque:10.3f}")
            
            last_print_time = current_sim_time

        # --- STEP ---
        mujoco.mj_step(model, data)
        viewer.sync()

        # Sync Physics to Real Time
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)