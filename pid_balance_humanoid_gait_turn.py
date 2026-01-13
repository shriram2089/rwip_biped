import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# 1. CONFIGURATION
# =========================================================
XML_FILE = "rwip_v4_KE_turn.xml" # Ensure this matches your file

# -- GEARS --
# -- GEARS --
GEAR_LEG   = 200.0   
GEAR_PITCH = 500.0   
GEAR_YAW   = 300.0   

# -- BALANCE PID (TUNED) --
PITCH_KP = 2500.0   # Strong P to catch falls
PITCH_KD = 200.0    # Reduced Damping slightly to prevent jitter
PITCH_KI = 400.0    # Strong Integral to hold position
MAX_I_PITCH = 250.0  

# -- TURN PID --
YAW_KP = 800.0
YAW_KD = 50.0
YAW_KI = 10.0
MAX_I_YAW = 20.0

# -- LEG GAINS (STIFF KNEES) --
HIP_KP, HIP_KD   = 150.0, 10.0
KNEE_KP, KNEE_KD = 500.0, 40.0  # Increased Stiffness to lock legs

# -- WALKING --
STEP_FREQ = 1.0   
STEP_AMP  = 0.35
KNEE_BEND = -0.1  
KNEE_LIFT = 0.6   

# Global State
WALK_ENABLED = False
# Command a slight forward lean (+2 deg) for safety
TARGET_PITCH = np.radians(2.0) 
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
        self.soft_start_done = False
        self.start_angles = {} 
        
    def soft_start(self, dt, current_angles):
        if not self.start_angles:
            self.start_angles = current_angles.copy()
            return current_angles['hip_l'], current_angles['hip_r'], \
                   current_angles['knee_l'], current_angles['knee_r'], "INIT"

        speed = 0.5 * dt 
        targets = {'hip_l': 0.0, 'hip_r': 0.0, 'knee_l': KNEE_BEND, 'knee_r': KNEE_BEND}
        
        max_diff = 0.0
        for k in targets:
            diff = targets[k] - self.start_angles[k]
            if abs(diff) > 0.001:
                self.start_angles[k] += np.sign(diff) * min(abs(diff), speed)
                max_diff = max(max_diff, abs(diff))
        
        if max_diff < 0.01:
            self.soft_start_done = True
            
        return self.start_angles['hip_l'], self.start_angles['hip_r'], \
               self.start_angles['knee_l'], self.start_angles['knee_r'], "SOFT_START"

    def update(self, dt, is_walking, current_angles):
        if not self.soft_start_done:
            return self.soft_start(dt, current_angles)

        if not is_walking:
            return 0.0, 0.0, KNEE_BEND, KNEE_BEND, "STAND"

        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi:
            self.phase -= 2 * np.pi
            
        hip_l = STEP_AMP * np.sin(self.phase)
        hip_r = STEP_AMP * np.sin(self.phase + np.pi)
        lift_l = max(0, np.sin(self.phase)) * KNEE_LIFT
        lift_r = max(0, np.sin(self.phase + np.pi)) * KNEE_LIFT
        
        knee_l = KNEE_BEND - lift_l
        knee_r = KNEE_BEND - lift_r
        
        return hip_l, hip_r, knee_l, knee_r, "WALK"

# =========================================================
# 4. MAIN LOOP
# =========================================================
def on_press(key):
    global WALK_ENABLED, TARGET_PITCH, TARGET_YAW
    try:
        if key == keyboard.Key.up:
            WALK_ENABLED = True
            TARGET_PITCH = np.radians(8.0) 
        elif key == keyboard.Key.down:
            WALK_ENABLED = False
            TARGET_PITCH = 0.0
        elif key == keyboard.Key.left:
            TARGET_YAW += np.radians(15.0) 
            print(f"CMD: Turn Left -> Target {np.degrees(TARGET_YAW):.1f}")
        elif key == keyboard.Key.right:
            TARGET_YAW -= np.radians(15.0) 
            print(f"CMD: Turn Right -> Target {np.degrees(TARGET_YAW):.1f}")
    except AttributeError: pass

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", 
                         "hip_motor_R", "knee_motor_R", 
                         "pitch_wheel_motor", "yaw_wheel_motor"] }
    
    j_ids = {
        'hip_l': model.joint("hip_L").id, 'knee_l': model.joint("knee_L").id,
        'hip_r': model.joint("hip_R").id, 'knee_r': model.joint("knee_R").id
    }

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    walker = GaitGenerator()
    
    pitch_integral = 0.0
    yaw_integral = 0.0
    prev_pitch = 0.0
    prev_yaw = 0.0
    is_first = True
    last_print = 0.0

    print(f"{'TIME':<6} | {'STATE':<10} | {'PITCH':<7} | {'YAW':<7}")
    print("-" * 60)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 1.15 
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- 1. SENSORS ---
            quat = data.qpos[3:7] 
            current_pitch = get_pitch_from_quat(quat)
            current_yaw = get_yaw_from_quat(quat)
            
            if is_first:
                pitch_vel = 0.0
                yaw_vel = 0.0
                prev_pitch = current_pitch
                prev_yaw = current_yaw
                TARGET_YAW = current_yaw 
                is_first = False
            else:
                pitch_vel = (current_pitch - prev_pitch) / dt
                yaw_diff = current_yaw - prev_yaw
                if yaw_diff > np.pi: yaw_diff -= 2*np.pi
                if yaw_diff < -np.pi: yaw_diff += 2*np.pi
                yaw_vel = yaw_diff / dt
                prev_pitch = current_pitch
                prev_yaw = current_yaw

            # --- SAFETY CUTOFF ---
            # If robot falls > 45 degrees, stop motors to prevent chaos
            if abs(np.degrees(current_pitch)) > 45.0:
                data.ctrl[:] = 0.0
                mujoco.mj_step(model, data)
                viewer.sync()
                continue

            # --- 2. LEG CONTROLLER ---
            curr_angles = {
                'hip_l': data.qpos[model.jnt_qposadr[j_ids['hip_l']]],
                'knee_l': data.qpos[model.jnt_qposadr[j_ids['knee_l']]],
                'hip_r': data.qpos[model.jnt_qposadr[j_ids['hip_r']]],
                'knee_r': data.qpos[model.jnt_qposadr[j_ids['knee_r']]]
            }
            for k in curr_angles:
                if not np.isscalar(curr_angles[k]): curr_angles[k] = curr_angles[k][0]

            t_hl, t_hr, t_kl, t_kr, state = walker.update(dt, WALK_ENABLED, curr_angles)

            # --- 3. PITCH PID ---
            p_error = current_pitch - TARGET_PITCH
            pitch_integral += p_error * dt
            pitch_integral = np.clip(pitch_integral, -MAX_I_PITCH/PITCH_KI, MAX_I_PITCH/PITCH_KI)
            pitch_torque = (PITCH_KP * p_error + 
                            PITCH_KI * pitch_integral + 
                            PITCH_KD * pitch_vel)

            # --- 4. YAW PID ---
            y_error = current_yaw - TARGET_YAW
            y_error = (y_error + np.pi) % (2 * np.pi) - np.pi
            yaw_integral += y_error * dt
            yaw_integral = np.clip(yaw_integral, -MAX_I_YAW/YAW_KI, MAX_I_YAW/YAW_KI)
            yaw_torque = (YAW_KP * y_error + 
                          YAW_KI * yaw_integral + 
                          YAW_KD * yaw_vel)

            # --- 5. APPLY ---
            tau_hl = -HIP_KP * (curr_angles['hip_l'] - t_hl) - HIP_KD * data.qvel[model.jnt_dofadr[j_ids['hip_l']]]
            tau_kl = -KNEE_KP * (curr_angles['knee_l'] - t_kl) - KNEE_KD * data.qvel[model.jnt_dofadr[j_ids['knee_l']]]
            tau_hr = -HIP_KP * (curr_angles['hip_r'] - t_hr) - HIP_KD * data.qvel[model.jnt_dofadr[j_ids['hip_r']]]
            tau_kr = -KNEE_KP * (curr_angles['knee_r'] - t_kr) - KNEE_KD * data.qvel[model.jnt_dofadr[j_ids['knee_r']]]

            data.ctrl[ids['hip_motor_L']]   = tau_hl / GEAR_LEG
            data.ctrl[ids['knee_motor_L']]  = tau_kl / GEAR_LEG
            data.ctrl[ids['hip_motor_R']]   = tau_hr / GEAR_LEG
            data.ctrl[ids['knee_motor_R']]  = tau_kr / GEAR_LEG
            
            data.ctrl[ids['pitch_wheel_motor']] = pitch_torque / GEAR_PITCH
            data.ctrl[ids['yaw_wheel_motor']]   = yaw_torque / GEAR_YAW

            if data.time - last_print > 0.1:
                print(f"{data.time:6.2f} | {state:10} | {np.degrees(current_pitch):7.2f} | {np.degrees(current_yaw):7.2f}")
                last_print = data.time

            mujoco.mj_step(model, data)
            viewer.sync()
            
            # --- CRASH FIX: ROBUST TIMING ---
            # Ensure sleep time is never negative
            time_until_next = model.opt.timestep - (time.time() - step_start)
            if time_until_next > 0:
                time.sleep(time_until_next)

    listener.stop()

if __name__ == "__main__":
    main()