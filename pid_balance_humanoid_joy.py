import mujoco
import mujoco.viewer
import numpy as np
import time
import math
import random
from pynput import keyboard # <--- The Fix

# =========================================================
# 1. SETUP
# =========================================================
XML_FILE = "rwip_v4.xml" 

# -- GEARS --
GEAR_HIP   = 200.0
GEAR_KNEE  = 200.0
GEAR_WHEEL = 150.0

# -- GAINS (Tuned for ~10kg Mass) --
BALANCE_KP = 800.0   
BALANCE_KD = 50.0 
BALANCE_KI = 500.0
MAX_I_TERM = 100.0  

HIP_KP, HIP_KD = 200.0, 15.0
KNEE_KP, KNEE_KD = 300.0, 20.0

# Global Control Variables
TARGET_PITCH = 0.0 
MANUAL_KICK = 0.0

# =========================================================
# 2. KEYBOARD CONTROLLER (pynput)
# =========================================================
def on_press(key):
    global TARGET_PITCH, MANUAL_KICK
    
    try:
        # Arrow Keys for Leaning
        if key == keyboard.Key.up:
            TARGET_PITCH -= np.radians(2.0)
            print(f"CMD: LEAN FORWARD | Target: {np.degrees(TARGET_PITCH):.1f}")
            
        elif key == keyboard.Key.down:
            TARGET_PITCH += np.radians(2.0)
            print(f"CMD: LEAN BACKWARD | Target: {np.degrees(TARGET_PITCH):.1f}")
            
        elif key == keyboard.Key.space:
            TARGET_PITCH = 0.0
            print("CMD: STOP (Reset)")
            
        # Character Keys
        elif hasattr(key, 'char') and key.char == 'k':
            MANUAL_KICK = random.choice([-80, 80])
            print(f"CMD: KICK! ({MANUAL_KICK} N)")
            
    except AttributeError:
        pass

# =========================================================
# 3. HELPER FUNCTIONS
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

def set_initial_state(data, model):
    # Lift Torso
    data.qpos[2] = 0.75 
    # Crouch legs to avoid singularity
    data.qpos[model.jnt_qposadr[model.joint("knee_L").id]] = -0.5
    data.qpos[model.jnt_qposadr[model.joint("knee_R").id]] = -0.5

# =========================================================
# 4. MAIN LOOP
# =========================================================
def main():
    global MANUAL_KICK
    
    # Load Model
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)

    # Get Motor IDs
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R"] }

    hip_L_id   = model.joint("hip_L").id
    knee_L_id  = model.joint("knee_L").id

    # Controller State
    prev_pitch = 0.0
    pitch_integral = 0.0
    is_first_step = True

    # Start Keyboard Listener (Non-blocking)
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    print("\n=== CONTROLS ACTIVATED ===")
    print("[UP]    Lean Forward")
    print("[DOWN]  Lean Backward")
    print("[SPACE] Reset to 0")
    print("[K]     Kick Robot")
    print("==========================\n")

    # Launch Passive Viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        
        mujoco.mj_resetData(model, data)
        set_initial_state(data, model)

        while viewer.is_running():
            step_start = time.time()
            
            # --- 0. RESET & DISTURBANCE ---
            data.qfrc_applied[:] = 0 # Clear previous forces
            
            if MANUAL_KICK != 0:
                # Apply force to Torso (Body ID 1) Y-axis
                # Note: We must verify Body ID 1 is Torso. Usually 0 is World, 1 is Root.
                data.qfrc_applied[1] = MANUAL_KICK 
                MANUAL_KICK = 0 # Impulse only

            # --- 1. SENSORS ---
            dt = model.opt.timestep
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

            # --- 2. CONTROL LOOP ---
            gain_scale = min(data.time / 1.0, 1.0) # Soft start 1 sec

            # A. Legs (PD)
            hip_torque  = gain_scale * ((-HIP_KP * hip_pos) - (HIP_KD * hip_vel))
            knee_torque = gain_scale * ((-KNEE_KP * knee_pos) - (KNEE_KD * knee_vel))

            # B. Balance (PID)
            error = pitch_rad - TARGET_PITCH
            
            if gain_scale == 1.0:
                pitch_integral += error * dt
                # Anti-Windup
                limit_val = MAX_I_TERM / BALANCE_KI
                pitch_integral = max(min(pitch_integral, limit_val), -limit_val)

            p_term = BALANCE_KP * error
            i_term = BALANCE_KI * pitch_integral
            d_term = BALANCE_KD * pitch_vel
            
            wheel_torque = gain_scale * (p_term + i_term + d_term)

            # --- 3. APPLY ---
            data.ctrl[ids['hip_motor_L']]   = hip_torque / GEAR_HIP
            data.ctrl[ids['knee_motor_L']]  = knee_torque / GEAR_KNEE
            data.ctrl[ids['wheel_motor_L']] = wheel_torque / GEAR_WHEEL
            
            data.ctrl[ids['hip_motor_R']]   = hip_torque / GEAR_HIP
            data.ctrl[ids['knee_motor_R']]  = knee_torque / GEAR_KNEE
            data.ctrl[ids['wheel_motor_R']] = wheel_torque / GEAR_WHEEL

            # --- 4. STEP ---
            mujoco.mj_step(model, data)
            viewer.sync()

            # Real-time sync
            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

    listener.stop()

if __name__ == "__main__":
    main()