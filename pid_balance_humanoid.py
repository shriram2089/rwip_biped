import mujoco
import mujoco.viewer
import numpy as np
import time
import math
import random

# =========================================================
# 1. SETUP & TUNING
# =========================================================
XML_FILE = "rwip_v4.xml" 

# -- GEARS --
GEAR_HIP   = 200.0
GEAR_KNEE  = 200.0
GEAR_WHEEL = 150.0

# -- POSTURE GAINS (Legs) --
HIP_KP = 200.0   
HIP_KD = 15.0

KNEE_KP = 300.0  
KNEE_KD = 20.0    

# -- BALANCE GAINS (PID) --
# BALANCE_KP = 220.0  # Increased slightly for stiffness
# BALANCE_KD = 14.0   # Damping

# # THE NEW INTEGRAL TERM
# BALANCE_KI = 150.0   # The "Memory" - Fixes the lean


BALANCE_KP = 800.0   
BALANCE_KD = 50.0 
BALANCE_KI = 500.0


MAX_I_TERM = 40.0   # Anti-Windup: Max torque the I-term can contribute (Nm)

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

# State variables
prev_pitch = 0.0
is_first_step = True
pitch_integral = 0.0 # NEW: Stores the accumulated error

# Kick variables
kick_active = False
kick_start_time = 0
kick_duration = 0.15 
next_kick_time = 4.0 

print(f"{'TIME':<8} | {'PITCH':<10} {'VEL':<10} | {'P_TRQ':<8} {'I_TRQ':<8} {'D_TRQ':<8} | {'STATUS':<15}")
print("-" * 90)

# =========================================================
# 4. LOOP
# =========================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    mujoco.mj_resetData(model, data)
    set_initial_state(data, tilt_deg=10) 

    while viewer.is_running():
        step_start = time.time()
        sim_time = data.time
        dt = model.opt.timestep

        # --- 0. RESET FORCES ---
        data.qfrc_applied[:] = 0

        # --- 1. SENSORS ---
        pitch_rad = get_torso_pitch(data)
        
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

        # --- 2. DISTURBANCE ---
        status = "BALANCING"
        if sim_time > next_kick_time and not kick_active:
            kick_active = True
            kick_start_time = sim_time
            kick_force = random.choice([-55, 55]) 
            next_kick_time = sim_time + 5.0
        
        if kick_active:
            if sim_time - kick_start_time < kick_duration:
                data.qfrc_applied[1] = kick_force 
                status = f"** KICK {kick_force}N **"
            else:
                kick_active = False 

        # --- 3. CONTROLLER ---
        gain_scale = min(sim_time / 1.0, 1.0) # Soft start

        # A. Posture (Legs - PD)
        hip_torque  = gain_scale * ((-HIP_KP * hip_pos) - (HIP_KD * hip_vel))
        knee_torque = gain_scale * ((-KNEE_KP * knee_pos) - (KNEE_KD * knee_vel))

        # B. Balance (Reaction Wheel - PID)
        error = pitch_rad - TARGET_PITCH
        
        # --- INTEGRAL CALCULATION ---
        if gain_scale == 1.0: # Only accumulate integral after soft start
            pitch_integral += error * dt
            
            # Anti-Windup: Clamp the integral term
            # This ensures I_torque never exceeds MAX_I_TERM
            limit_val = MAX_I_TERM / BALANCE_KI
            pitch_integral = max(min(pitch_integral, limit_val), -limit_val)
        
        # Calculate individual terms for debugging
        p_term = BALANCE_KP * error
        i_term = BALANCE_KI * pitch_integral
        d_term = BALANCE_KD * pitch_vel
        
        wheel_torque = gain_scale * (p_term + i_term + d_term)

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
            print(f"{sim_time:8.2f} | {p_deg:10.3f} {pitch_vel:10.3f} | {p_term:8.1f} {i_term:8.1f} {d_term:8.1f} | {status}")

        time_until_next = model.opt.timestep - (time.time() - step_start)
        if time_until_next > 0:
            time.sleep(time_until_next)