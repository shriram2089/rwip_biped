import mujoco
import mujoco.viewer
import numpy as np
import time
import math
import random

# =========================================================
# 1. SETUP & TUNING
# =========================================================
XML_FILE = "rwip_v3.xml" 

# -- GEARS --
GEAR_HIP   = 200.0
GEAR_KNEE  = 200.0
GEAR_WHEEL = 150.0

# -- GAINS --
HIP_KP = 200.0   
HIP_KD = 15.0

KNEE_KP = 300.0  
KNEE_KD = 20.0    

BALANCE_KP = 180.0 
BALANCE_KD = 12.0  

TARGET_PITCH = 0.0 

# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================
def get_torso_pitch(data):
    w = data.qpos[3]
    x = data.qpos[4]
    y = data.qpos[5]
    z = data.qpos[6]
    sin_p = 2 * (w * y - z * x)
    if abs(sin_p) >= 1:
        pitch = math.copysign(np.pi / 2, sin_p)
    else:
        pitch = np.arcsin(sin_p)
    return pitch

def set_initial_state(data, tilt_deg):
    data.qpos[2] = 0.75 
    half_angle = np.radians(tilt_deg) / 2
    data.qpos[3] = np.cos(half_angle)
    data.qpos[4] = 0
    data.qpos[5] = np.sin(half_angle)
    data.qpos[6] = 0
    data.qpos[model.jnt_qposadr[model.joint("knee_L").id]] = -0.5
    data.qpos[model.jnt_qposadr[model.joint("knee_R").id]] = -0.5

# =========================================================
# 3. INIT
# =========================================================
model = mujoco.MjModel.from_xml_path(XML_FILE)
data = mujoco.MjData(model)

motor_ids = {
    'hip_L':   mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hip_motor_L"),
    'knee_L':  mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_motor_L"),
    'wheel_L': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_motor_L"),
    'hip_R':   mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hip_motor_R"),
    'knee_R':  mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_motor_R"),
    'wheel_R': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_motor_R"),
}

hip_L_id   = model.joint("hip_L").id
knee_L_id  = model.joint("knee_L").id

# State
prev_pitch = 0.0
is_first_step = True

# Kick State
kick_active = False
kick_start_time = 0
kick_duration = 0.20 # Apply force for 200ms
kick_force = 0
next_kick_time = 4.0 # First kick at 4s

print(f"{'TIME':<8} | {'PITCH':<10} {'VEL':<10} | {'WHEEL_TRQ':<10} | {'STATUS':<15}")
print("-" * 75)

# =========================================================
# 4. LOOP
# =========================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    mujoco.mj_resetData(model, data)
    set_initial_state(data, tilt_deg=15) 

    while viewer.is_running():
        step_start = time.time()
        sim_time = data.time

        # --- 0. RESET FORCES ---
        # Crucial: Clear previous forces so they don't stick forever
        data.qfrc_applied[:] = 0

        # --- 1. SENSORS ---
        pitch_rad = get_torso_pitch(data)
        dt = model.opt.timestep
        if is_first_step:
            pitch_vel = 0.0
            prev_pitch = pitch_rad
            is_first_step = False
        else:
            pitch_vel = (pitch_rad - prev_pitch) / dt
            prev_pitch = pitch_rad

        hip_pos  = data.qpos[model.jnt_qposadr[hip_L_id]]
        hip_vel  = data.qvel[model.jnt_dofadr[hip_L_id]]
        knee_pos = data.qpos[model.jnt_qposadr[knee_L_id]]
        knee_vel = data.qvel[model.jnt_dofadr[knee_L_id]]

        # --- 2. DISTURBANCE MANAGER ---
        status = "BALANCING"
        
        # Start a new kick?
        if sim_time > next_kick_time and not kick_active:
            kick_active = True
            kick_start_time = sim_time
            kick_force = random.choice([-50, 50]) # Newtons (Reduced slightly for safety)
            next_kick_time = sim_time + 4.0 # Schedule next one
        
        # Apply active kick
        if kick_active:
            if sim_time - kick_start_time < kick_duration:
                # Apply force to Torso Y-axis (Index 1 of freejoint root)
                data.qfrc_applied[1] = kick_force 
                status = f"** KICK {kick_force}N **"
            else:
                kick_active = False # Stop kicking

        # --- 3. CONTROLLER ---
        gain_scale = min(sim_time / 1.0, 1.0)

        # Posture
        hip_torque  = gain_scale * ((-HIP_KP * hip_pos) - (HIP_KD * hip_vel))
        knee_torque = gain_scale * ((-KNEE_KP * knee_pos) - (KNEE_KD * knee_vel))

        # Balance
        error = pitch_rad - TARGET_PITCH
        wheel_torque = gain_scale * ((BALANCE_KP * error) + (BALANCE_KD * pitch_vel))

        # --- 4. APPLY ---
        data.ctrl[motor_ids['hip_L']]   = hip_torque / GEAR_HIP
        data.ctrl[motor_ids['knee_L']]  = knee_torque / GEAR_KNEE
        data.ctrl[motor_ids['wheel_L']] = wheel_torque / GEAR_WHEEL
        
        data.ctrl[motor_ids['hip_R']]   = hip_torque / GEAR_HIP
        data.ctrl[motor_ids['knee_R']]  = knee_torque / GEAR_KNEE
        data.ctrl[motor_ids['wheel_R']] = wheel_torque / GEAR_WHEEL

        # --- 5. STEP ---
        mujoco.mj_step(model, data)
        viewer.sync()
        
        if data.time % 0.1 < model.opt.timestep:
            p_deg = np.degrees(pitch_rad)
            print(f"{sim_time:8.2f} | {p_deg:10.3f} {pitch_vel:10.3f} | {wheel_torque:10.3f} | {status}")

        time_until_next = model.opt.timestep - (time.time() - step_start)
        if time_until_next > 0:
            time.sleep(time_until_next)