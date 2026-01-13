import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# 1. TUNING & CONFIG
# =========================================================
XML_FILE = "biped_yaw_fixed_final.xml"
XML_FILE = "rwip_v4_KE_turn_hw.xml"


# -- GEARS (Must match XML) --
GEAR_LEG   = 50.0   
GEAR_WHEEL = 50.0   

# -- BALANCE PID (PITCH) --
PITCH_KP = 800.0    
PITCH_KD = 60.0     
PITCH_KI = 0.0      
MAX_PITCH_TRQ = 5.0 

# -- YAW PID --
YAW_KP = 150.0
YAW_KD = 15.0

# -- LEG GAINS --
HIP_KP, HIP_KD   = 200.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 10.0

# # -- WALKING 
# --
STEP_FREQ = 1.6    
STEP_AMP  = 0.2    
KNEE_LIFT = 0.3    

# STEP_FREQ = 1.3   # Steps per second (Hz)
# STEP_AMP  = 0.4 # Hip Swing Amplitude (Radians) roughly 20 deg
# KNEE_LIFT = 0.5   # How much to bend knee during swing

WALK_ENABLED = False

# -- OFFSET --
TARGET_PITCH = np.radians(-2.0) 
TARGET_YAW = 0.0

# =========================================================
# 2. HELPER MATH
# =========================================================
def get_yaw_from_quat(q):
    w, x, y, z = q
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    return np.arctan2(siny_cosp, cosy_cosp)

def get_pitch_from_quat(q):
    w, x, y, z = q
    sinp = 2 * (w * y - z * x)
    return np.arcsin(np.clip(sinp, -1, 1))

# =========================================================
# 3. GAIT GENERATOR
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0 
        
    def update(self, dt, is_walking):
        if not is_walking:
            return 0.0, 0.0, -0.1, -0.1 

        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi:
            self.phase -= 2 * np.pi
            
        hip_l = STEP_AMP * np.sin(self.phase)
        hip_r = STEP_AMP * np.sin(self.phase + np.pi)
        
        lift_l = max(0, np.sin(self.phase)) * KNEE_LIFT
        lift_r = max(0, np.sin(self.phase + np.pi)) * KNEE_LIFT
        
        knee_l = -0.1 - lift_l
        knee_r = -0.1 - lift_r
        
        return hip_l, hip_r, knee_l, knee_r

# =========================================================
# 4. KEYBOARD INPUT
# =========================================================
def on_press(key):
    global WALK_ENABLED, TARGET_YAW, TARGET_PITCH
    try:
        if key == keyboard.Key.up:
            WALK_ENABLED = True
            print(">> CMD: WALK")
        elif key == keyboard.Key.down:
            WALK_ENABLED = False
            print(">> CMD: STOP")
        elif key == keyboard.Key.left:
            TARGET_YAW += 0.1 
            print(f">> CMD: TURN LEFT (Tgt: {TARGET_YAW:.2f})")
        elif key == keyboard.Key.right:
            TARGET_YAW -= 0.1 
            print(f">> CMD: TURN RIGHT (Tgt: {TARGET_YAW:.2f})")
        elif key.char == 'w':
            TARGET_PITCH += np.radians(1.0)
            print(f">> BAL: Lean BACK ({np.degrees(TARGET_PITCH):.1f} deg)")
        elif key.char == 's':
            TARGET_PITCH -= np.radians(1.0)
            print(f">> BAL: Lean FWD ({np.degrees(TARGET_PITCH):.1f} deg)")
    except AttributeError: pass

# =========================================================
# 5. MAIN LOOP
# =========================================================
def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R",
                         "wheel_motor_yaw"] }
    
    j_ids = {
        'hip_l': model.joint("hip_L").id, 'knee_l': model.joint("knee_L").id,
        'hip_r': model.joint("hip_R").id, 'knee_r': model.joint("knee_R").id
    }

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    walker = GaitGenerator()
    
    prev_pitch = 0.0
    prev_yaw = 0.0
    pitch_integral = 0.0
    is_first = True

    print("\n=== ROBUST CONTROLLER ===")
    print(" [UP/DOWN]   Walk / Stop")
    print(" [LEFT/RIGHT] Turn")
    print(" [W / S]      Trim Pitch")
    print("=========================\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.88 
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- 1. SENSORS ---
            quat = data.qpos[3:7] 
            current_pitch = get_pitch_from_quat(quat)
            current_yaw   = get_yaw_from_quat(quat)
            
            if is_first:
                pitch_vel = 0.0
                yaw_vel = 0.0
                prev_pitch = current_pitch
                prev_yaw = current_yaw
                is_first = False
            else:
                pitch_vel = (current_pitch - prev_pitch) / dt
                yaw_vel   = (current_yaw - prev_yaw) / dt
                prev_pitch = current_pitch
                prev_yaw = current_yaw

            # --- SAFETY CUTOFF ---
            if abs(np.degrees(current_pitch)) > 45.0:
                data.ctrl[:] = 0.0
                mujoco.mj_step(model, data)
                viewer.sync()
                continue

            # --- 2. GAIT ---
            t_hl, t_hr, t_kl, t_kr = walker.update(dt, WALK_ENABLED)

            # --- 3. PITCH PID ---
            p_error = current_pitch - TARGET_PITCH
            pitch_integral += p_error * dt
            pitch_integral = np.clip(pitch_integral, -5.0, 5.0)
            
            pitch_torque = (PITCH_KP * p_error + 
                            PITCH_KI * pitch_integral + 
                            PITCH_KD * pitch_vel)
            
            # --- 4. YAW PID ---
            y_error = current_yaw - TARGET_YAW
            yaw_torque = (YAW_KP * y_error + YAW_KD * yaw_vel)
            
            # --- 5. LEG CONTROL ---
            q_hl = data.qpos[model.jnt_qposadr[j_ids['hip_l']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['hip_l']]]) else data.qpos[model.jnt_qposadr[j_ids['hip_l']]]
            v_hl = data.qvel[model.jnt_dofadr[j_ids['hip_l']]][0] if not np.isscalar(data.qvel[model.jnt_dofadr[j_ids['hip_l']]]) else data.qvel[model.jnt_dofadr[j_ids['hip_l']]]
            
            q_kl = data.qpos[model.jnt_qposadr[j_ids['knee_l']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['knee_l']]]) else data.qpos[model.jnt_qposadr[j_ids['knee_l']]]
            v_kl = data.qvel[model.jnt_dofadr[j_ids['knee_l']]][0] if not np.isscalar(data.qvel[model.jnt_dofadr[j_ids['knee_l']]]) else data.qvel[model.jnt_dofadr[j_ids['knee_l']]]
            
            q_hr = data.qpos[model.jnt_qposadr[j_ids['hip_r']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['hip_r']]]) else data.qpos[model.jnt_qposadr[j_ids['hip_r']]]
            v_hr = data.qvel[model.jnt_dofadr[j_ids['hip_r']]][0] if not np.isscalar(data.qvel[model.jnt_dofadr[j_ids['hip_r']]]) else data.qvel[model.jnt_dofadr[j_ids['hip_r']]]

            q_kr = data.qpos[model.jnt_qposadr[j_ids['knee_r']]][0] if not np.isscalar(data.qpos[model.jnt_qposadr[j_ids['knee_r']]]) else data.qpos[model.jnt_qposadr[j_ids['knee_r']]]
            v_kr = data.qvel[model.jnt_dofadr[j_ids['knee_r']]][0] if not np.isscalar(data.qvel[model.jnt_dofadr[j_ids['knee_r']]]) else data.qvel[model.jnt_dofadr[j_ids['knee_r']]]

            tau_hl = -HIP_KP * (q_hl - t_hl) - HIP_KD * v_hl
            tau_kl = -KNEE_KP * (q_kl - t_kl) - KNEE_KD * v_kl
            tau_hr = -HIP_KP * (q_hr - t_hr) - HIP_KD * v_hr
            tau_kr = -KNEE_KP * (q_kr - t_kr) - KNEE_KD * v_kr

            # --- 6. APPLY ---
            data.ctrl[ids['hip_motor_L']]  = tau_hl / GEAR_LEG
            data.ctrl[ids['knee_motor_L']] = tau_kl / GEAR_LEG
            data.ctrl[ids['hip_motor_R']]  = tau_hr / GEAR_LEG
            data.ctrl[ids['knee_motor_R']] = tau_kr / GEAR_LEG
            
            data.ctrl[ids['wheel_motor_L']] = pitch_torque / GEAR_WHEEL
            data.ctrl[ids['wheel_motor_R']] = pitch_torque / GEAR_WHEEL
            data.ctrl[ids['wheel_motor_yaw']] = yaw_torque / GEAR_WHEEL

            mujoco.mj_step(model, data)
            viewer.sync()
            
            # --- FIXED TIMING LOGIC ---
            # Calculate sleep time ONCE to avoid race condition/negative sleep error
            elapsed = time.time() - step_start
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    listener.stop()

if __name__ == "__main__":
    main()