import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# 1. CONFIGURATION
# =========================================================
XML_FILE = "rwip_v4_KE_1RW_3.xml"

# -- GEARS --
GEAR_LEG   = 200.0   
GEAR_WHEEL = 500.0   

# -- BALANCE PID (High Authority) --
BALANCE_KP = 2000.0   # Strong P to react fast
BALANCE_KD = 150.0    # High D to stop oscillations
BALANCE_KI = 120.0    # High I to erase the -1.4 deg lean
MAX_I_TERM = 500.0    # Allow enough torque accumulation to hold 18kg

# -- LEG GAINS --
HIP_KP, HIP_KD   = 150.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 15.0  

# -- WALKING PARAMETERS --
STEP_FREQ = 1.0   
STEP_AMP  = 0.35
KNEE_BEND = -0.1  
KNEE_LIFT = 0.6   

# Global State
WALK_ENABLED = False
TARGET_PITCH = 0.0

# =========================================================
# 2. GAIT GENERATOR (Soft Start)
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
# 3. INPUT
# =========================================================
def on_press(key):
    global WALK_ENABLED, TARGET_PITCH
    try:
        if key == keyboard.Key.up:
            WALK_ENABLED = True
            TARGET_PITCH = np.radians(5.0) 
        elif key == keyboard.Key.down:
            WALK_ENABLED = False
            TARGET_PITCH = 0.0
    except AttributeError: pass

# =========================================================
# 4. MAIN LOOP
# =========================================================
def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", 
                         "hip_motor_R", "knee_motor_R", 
                         "reaction_wheel_motor"] }
    
    j_ids = {
        'hip_l': model.joint("hip_L").id, 'knee_l': model.joint("knee_L").id,
        'hip_r': model.joint("hip_R").id, 'knee_r': model.joint("knee_R").id
    }

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    walker = GaitGenerator()
    
    prev_pitch = 0.0
    pitch_integral = 0.0
    is_first = True
    last_print = 0.0

    print(f"{'TIME':<6} | {'STATE':<10} | {'PITCH':<7} | {'TRQ_WHEEL':<10}")
    print("-" * 60)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 1.15 
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            w, x, y, z = data.qpos[3:7]
            sin_p = 2 * (w * y - z * x)
            pitch_rad = np.arcsin(np.clip(sin_p, -1, 1))
            pitch_deg = np.degrees(pitch_rad)
            
            if is_first:
                pitch_vel = 0.0
                prev_pitch = pitch_rad
                is_first = False
            else:
                pitch_vel = (pitch_rad - prev_pitch) / dt
                prev_pitch = pitch_rad

            curr_angles = {
                'hip_l': data.qpos[model.jnt_qposadr[j_ids['hip_l']]],
                'knee_l': data.qpos[model.jnt_qposadr[j_ids['knee_l']]],
                'hip_r': data.qpos[model.jnt_qposadr[j_ids['hip_r']]],
                'knee_r': data.qpos[model.jnt_qposadr[j_ids['knee_r']]]
            }
            # Safety for scalars
            for k in curr_angles:
                if not np.isscalar(curr_angles[k]): curr_angles[k] = curr_angles[k][0]

            t_hl, t_hr, t_kl, t_kr, state = walker.update(dt, WALK_ENABLED, curr_angles)

            error = pitch_rad - TARGET_PITCH
            pitch_integral += error * dt
            pitch_integral = np.clip(pitch_integral, -MAX_I_TERM/BALANCE_KI, MAX_I_TERM/BALANCE_KI)
            wheel_torque = (BALANCE_KP * error + 
                            BALANCE_KI * pitch_integral + 
                            BALANCE_KD * pitch_vel)

            tau_hl = -HIP_KP * (curr_angles['hip_l'] - t_hl) - HIP_KD * data.qvel[model.jnt_dofadr[j_ids['hip_l']]]
            tau_kl = -KNEE_KP * (curr_angles['knee_l'] - t_kl) - KNEE_KD * data.qvel[model.jnt_dofadr[j_ids['knee_l']]]
            tau_hr = -HIP_KP * (curr_angles['hip_r'] - t_hr) - HIP_KD * data.qvel[model.jnt_dofadr[j_ids['hip_r']]]
            tau_kr = -KNEE_KP * (curr_angles['knee_r'] - t_kr) - KNEE_KD * data.qvel[model.jnt_dofadr[j_ids['knee_r']]]

            data.ctrl[ids['hip_motor_L']]   = tau_hl / GEAR_LEG
            data.ctrl[ids['knee_motor_L']]  = tau_kl / GEAR_LEG
            data.ctrl[ids['hip_motor_R']]   = tau_hr / GEAR_LEG
            data.ctrl[ids['knee_motor_R']]  = tau_kr / GEAR_LEG
            data.ctrl[ids['reaction_wheel_motor']] = wheel_torque / GEAR_WHEEL

            if data.time - last_print > 0.1:
                print(f"{data.time:6.2f} | {state:10} | {pitch_deg:7.2f} | {wheel_torque:8.1f}")
                last_print = data.time

            mujoco.mj_step(model, data)
            viewer.sync()
            
            t_wait = model.opt.timestep - (time.time() - step_start)
            if t_wait > 0: time.sleep(t_wait)

    listener.stop()

if __name__ == "__main__":
    main()