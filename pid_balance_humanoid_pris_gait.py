import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# 1. CONFIGURATION
# =========================================================
XML_FILE = "prismatic_knee_biped.xml"
XML_FILE = "rwip_v4_KE_pris.xml"


# -- GEARS --
GEAR_HIP   = 200.0
GEAR_KNEE  = 1000.0  
GEAR_WHEEL = 150.0

# -- BALANCE PID --
BALANCE_KP = 1000.0   
BALANCE_KD = 50.0    
BALANCE_KI = 500.0
MAX_I_TERM = 100.0  

# -- LEG GAINS --
HIP_KP, HIP_KD   = 150.0, 10.0
# Very high stiffness to force the linear actuator to move
KNEE_KP, KNEE_KD = 8000.0, 400.0 

# -- WALKING PARAMETERS (The Fix) --
STEP_FREQ = 0.8   # Slower: Gives time for leg to lift
STEP_AMP  = 0.25  # Smaller steps: Less wobble
STANDING_EXT = 0.45 
KNEE_LIFT = 0.20  # Higher lift: Clears ground even with lag

# Global State
WALK_ENABLED = False
TARGET_PITCH = 0.0

# =========================================================
# 2. GAIT GENERATOR
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0 
        self.amp_scalar = 0.0
        
    def update(self, dt, is_walking):
        if not is_walking:
            self.amp_scalar = 0.0
            return 0.0, 0.0, STANDING_EXT, STANDING_EXT, "STAND"

        # Ramp up speed to prevent "kick" start
        if self.amp_scalar < 1.0:
            self.amp_scalar += 0.5 * dt

        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi:
            self.phase -= 2 * np.pi
            
        curr_amp = STEP_AMP * self.amp_scalar
            
        hip_l = curr_amp * np.sin(self.phase)
        hip_r = curr_amp * np.sin(self.phase + np.pi)
        
        # Lift Logic (Cosine phase for retraction at mid-swing)
        retract_l = max(0, np.cos(self.phase)) * KNEE_LIFT
        retract_r = max(0, np.cos(self.phase + np.pi)) * KNEE_LIFT
        
        knee_l = STANDING_EXT - retract_l
        knee_r = STANDING_EXT - retract_r
        
        state_str = "L_SWING" if retract_l > 0.01 else "R_SWING"
        return hip_l, hip_r, knee_l, knee_r, state_str

# =========================================================
# 3. INPUT
# =========================================================
def on_press(key):
    global WALK_ENABLED, TARGET_PITCH
    try:
        if key == keyboard.Key.up:
            WALK_ENABLED = True
            TARGET_PITCH = np.radians(5.0) # Lean forward 5 deg to help momentum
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
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R"] }
    
    j_ids = {
        'hip_L': model.joint("hip_L").id, 'knee_L': model.joint("knee_L").id,
        'hip_R': model.joint("hip_R").id, 'knee_R': model.joint("knee_R").id
    }

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    walker = GaitGenerator()
    
    prev_pitch = 0.0
    pitch_integral = 0.0
    is_first = True
    last_print = 0.0

    print(f"{'TIME':<6} | {'GAIT':<8} | {'PITCH':<7} | {'L_KNEE (Tgt/Act)':<18} | {'R_KNEE (Tgt/Act)':<18}")
    print("-" * 80)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.85 
        
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- SENSORS ---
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

            # --- CONTROL ---
            t_hip_l, t_hip_r, t_knee_l, t_knee_r, gait_state = walker.update(dt, WALK_ENABLED)

            # Balance
            error = pitch_rad - TARGET_PITCH
            pitch_integral += error * dt
            pitch_integral = np.clip(pitch_integral, -MAX_I_TERM/BALANCE_KI, MAX_I_TERM/BALANCE_KI)
            wheel_torque = (BALANCE_KP * error + 
                            BALANCE_KI * pitch_integral + 
                            BALANCE_KD * pitch_vel)

            # Legs (PD)
            # Scalar handling for 1-DOF joints
            q_hl = data.qpos[model.jnt_qposadr[j_ids['hip_L']]]
            dq_hl = data.qvel[model.jnt_dofadr[j_ids['hip_L']]]
            tau_hl = -HIP_KP * (q_hl - t_hip_l) - HIP_KD * dq_hl
            
            q_kl_val = data.qpos[model.jnt_qposadr[j_ids['knee_L']]]
            # Handle potential array vs scalar
            q_kl_scalar = float(q_kl_val) if np.isscalar(q_kl_val) else q_kl_val[0]
            dq_kl = data.qvel[model.jnt_dofadr[j_ids['knee_L']]]
            tau_kl = -KNEE_KP * (q_kl_scalar - t_knee_l) - KNEE_KD * dq_kl 

            q_hr = data.qpos[model.jnt_qposadr[j_ids['hip_R']]]
            dq_hr = data.qvel[model.jnt_dofadr[j_ids['hip_R']]]
            tau_hr = -HIP_KP * (q_hr - t_hip_r) - HIP_KD * dq_hr
            
            q_kr_val = data.qpos[model.jnt_qposadr[j_ids['knee_R']]]
            q_kr_scalar = float(q_kr_val) if np.isscalar(q_kr_val) else q_kr_val[0]
            dq_kr = data.qvel[model.jnt_dofadr[j_ids['knee_R']]]
            tau_kr = -KNEE_KP * (q_kr_scalar - t_knee_r) - KNEE_KD * dq_kr

            # --- APPLY ---
            data.ctrl[ids['hip_motor_L']]   = tau_hl / GEAR_HIP
            data.ctrl[ids['knee_motor_L']]  = tau_kl / GEAR_KNEE
            data.ctrl[ids['wheel_motor_L']] = wheel_torque / GEAR_WHEEL
            
            data.ctrl[ids['hip_motor_R']]   = tau_hr / GEAR_HIP
            data.ctrl[ids['knee_motor_R']]  = tau_kr / GEAR_KNEE
            data.ctrl[ids['wheel_motor_R']] = wheel_torque / GEAR_WHEEL

            # --- DEBUG PRINT ---
            if data.time - last_print > 0.1:
                print(f"{data.time:6.2f} | {gait_state:8} | {pitch_deg:7.2f} | "
                      f"L: {t_knee_l:.2f} / {q_kl_scalar:.2f} | "
                      f"R: {t_knee_r:.2f} / {q_kr_scalar:.2f}")
                last_print = data.time

            mujoco.mj_step(model, data)
            viewer.sync()
            
            t_wait = model.opt.timestep - (time.time() - step_start)
            if t_wait > 0: time.sleep(t_wait)

    listener.stop()

if __name__ == "__main__":
    main()