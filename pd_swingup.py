import mujoco
import mujoco.viewer
import numpy as np
import time

# =========================================================
# 1. PARAMETERS (The "Never Give Up" Tune)
# =========================================================
XML_FILE = "rwip_v2_swingup.xml" 

# Knee
KNEE_KP = 800.0   
KNEE_KD = 50.0    

# -- Balance PID --
ENTRY_KP = 60.0    
HOLD_KP  = 160.0   # (Was 150) Slightly stronger hold
BALANCE_KD = 10.0  

# Gravity Comp
GRAVITY_COMP_GAIN = 55.0 

# Integral (The Anti-Lean)
BALANCE_KI = 15.0  # (Was 10) Increased to fix the persistent -10 deg lean
MAX_I_TERM = 50.0  

# -- Swing-Up --
SWING_TORQUE = 50.0 

# -- ZONES --
# Coast: 60 deg to 45 deg (Silent transition)
# Balance: < 45 deg (Active fighting)
COAST_ANGLE_DEG = 60.0
CATCH_ANGLE_DEG = 45.0   # (Was 20.0) Widened to prevent "giving up"

# Safety
MAX_CONTROL_TORQUE = 150.0 

# =========================================================
# 2. INIT
# =========================================================
model = mujoco.MjModel.from_xml_path(XML_FILE)
data = mujoco.MjData(model)

ankle_id = model.joint("ankle_joint").id
knee_id  = model.joint("knee_joint").id
wheel_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_actuator")
knee_actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_actuator")

print_interval = 0.05
last_print_time = 0
integral_error = 0.0

print(f"{'TIME':<8} | {'PITCH':<8} | {'MODE':<10} | {'TRQ':<8} | {'G-TERM'}")
print("-" * 65)

# =========================================================
# 3. LOOP
# =========================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    mujoco.mj_resetData(model, data)
    
    while viewer.is_running():
        step_start = time.time()

        # Sensors
        pitch_rad = data.qpos[model.jnt_qposadr[ankle_id]]
        pitch_vel = data.qvel[model.jnt_dofadr[ankle_id]]
        knee_rad = data.qpos[model.jnt_qposadr[knee_id]]
        knee_vel = data.qvel[model.jnt_dofadr[knee_id]]
        pitch_deg = np.degrees(pitch_rad)

        # 1. Knee Lock
        knee_torque = (-KNEE_KP * knee_rad) - (KNEE_KD * knee_vel)

        # 2. Logic
        wheel_torque = 0.0
        g_term = 0.0
        
        # --- ZONE 3: BALANCE (The Fight Zone) ---
        if abs(pitch_deg) < CATCH_ANGLE_DEG:
            mode = "BALANCE"
            
            # Gain Scheduling
            kp = ENTRY_KP if abs(pitch_deg) > 10 else HOLD_KP
            
            # Integral (Accumulate unless we are falling fast)
            if abs(pitch_vel) < 3.0:
                integral_error += pitch_rad * model.opt.timestep
            else:
                integral_error = 0.0
            i_term = np.clip(BALANCE_KI * integral_error, -MAX_I_TERM, MAX_I_TERM)
            
            # Gravity Comp
            g_term = GRAVITY_COMP_GAIN * np.sin(pitch_rad)

            # PID
            p_term = kp * (pitch_rad - 0.0)
            d_term = BALANCE_KD * pitch_vel
            
            wheel_torque = p_term + d_term + i_term + g_term
            wheel_torque = np.clip(wheel_torque, -MAX_CONTROL_TORQUE, MAX_CONTROL_TORQUE)
            
        # --- ZONE 2: COAST (The Quiet Zone) ---
        elif abs(pitch_deg) < COAST_ANGLE_DEG:
            mode = "COAST"
            integral_error = 0.0
            wheel_torque = 0.0 # Let gravity pull us into the Balance Zone
            
        # --- ZONE 1: SWING (The Pump Zone) ---
        else:
            mode = "SWING"
            integral_error = 0.0 
            
            # Bang-Bang Logic
            if abs(pitch_vel) < 0.1:
                torque_dir = np.sign(pitch_rad)
            else:
                torque_dir = -np.sign(pitch_vel)
                
            wheel_torque = torque_dir * SWING_TORQUE
            wheel_torque = np.clip(wheel_torque, -MAX_CONTROL_TORQUE, MAX_CONTROL_TORQUE)

        # Apply
        data.ctrl[knee_actuator_id] = knee_torque
        data.ctrl[wheel_actuator_id] = wheel_torque

        # Log
        if data.time - last_print_time > print_interval:
            print(f"{data.time:8.2f} | {pitch_deg:8.1f} | {mode:10} | {wheel_torque:6.1f} | {g_term:6.1f}")
            last_print_time = data.time

        mujoco.mj_step(model, data)
        viewer.sync()
        
        dt = model.opt.timestep - (time.time() - step_start)
        if dt > 0: time.sleep(dt)