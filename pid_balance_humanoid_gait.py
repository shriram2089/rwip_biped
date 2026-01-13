import mujoco
import mujoco.viewer
import numpy as np
import time
import math
import random
from pynput import keyboard

# =========================================================
# 1. TUNING & CONFIG
# =========================================================
XML_FILE = "rwip_v4.xml" 
XML_FILE = "rwip_v4_KE.xml"
XML_FILE = "rwip_v4_terrain.xml" 
# XML_FILE = "rwip_v4_KE_pris.xml"

 


# -- GEARS (Must match XML) --
GEAR_HIP   = 200.0
GEAR_KNEE  = 200.0
GEAR_WHEEL = 150.0

# -- BALANCE PID (Reaction Wheel) --
# High gains to handle the walking disturbances
BALANCE_KP = 800.0   
BALANCE_KD = 60.0    # Increased damping for stability while walking
BALANCE_KI = 500.0
MAX_I_TERM = 100.0  

# -- LEG GAINS (Stiff but compliant enough to move) --
HIP_KP, HIP_KD   = 150.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 15.0

# -- WALKING PARAMETERS --
STEP_FREQ = 1.5   # Steps per second (Hz)
STEP_AMP  = 0.35  # Hip Swing Amplitude (Radians) roughly 20 deg
KNEE_LIFT = 0.5   # How much to bend knee during swing

# Global State
WALK_ENABLED = False
TARGET_PITCH = 0.0

# =========================================================
# 2. GAIT GENERATOR
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0 # 0 to 2pi
        
    def update(self, dt, is_walking):
        if not is_walking:
            # Stand still pose
            return 0.0, 0.0, -0.1, -0.1 # Hip_L, Hip_R, Knee_L, Knee_R

        # Increment Phase
        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi:
            self.phase -= 2 * np.pi
            
        # --- SIMPLE SINE GAIT ---
        # Hip: Sine wave
        # Left moves sin(t), Right moves sin(t + pi) (Opposite)
        hip_l = STEP_AMP * np.sin(self.phase)
        hip_r = STEP_AMP * np.sin(self.phase + np.pi)
        
        # Knee: Retract leg when swinging forward (positive hip velocity)
        # We use a simple heuristic: Lift knee based on hip phase
        lift_l = max(0, np.sin(self.phase)) * KNEE_LIFT
        lift_r = max(0, np.sin(self.phase + np.pi)) * KNEE_LIFT
        
        # Knee target (Straight = 0, Bent = -Val)
        knee_l = -0.1 - lift_l # Base bend -0.1
        knee_r = -0.1 - lift_r
        
        return hip_l, hip_r, knee_l, knee_r

# =========================================================
# 3. KEYBOARD INPUT
# =========================================================
def on_press(key):
    global WALK_ENABLED
    try:
        if key == keyboard.Key.up:
            WALK_ENABLED = True
            print("CMD: WALKING STARTED")
        elif key == keyboard.Key.down:
            WALK_ENABLED = False
            print("CMD: STOPPED")
    except AttributeError:
        pass

# =========================================================
# 4. MAIN LOOP
# =========================================================
def main():
    # Setup
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    # Motor IDs
    ids = { name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) 
            for name in ["hip_motor_L", "knee_motor_L", "wheel_motor_L",
                         "hip_motor_R", "knee_motor_R", "wheel_motor_R"] }
    
    hip_L_id = model.joint("hip_L").id
    knee_L_id = model.joint("knee_L").id

    # Listeners/Classes
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    walker = GaitGenerator()
    
    # State
    prev_pitch = 0.0
    pitch_integral = 0.0
    is_first_step = True
    
    # Lift robot start
    data.qpos[2] = 0.85

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.85
        
        print("\n=== CONTROLS ===")
        print("PRESS [UP] TO WALK")
        print("PRESS [DOWN] TO STOP")
        print("==================\n")

        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep
            
            # --- 1. SENSOR FUSION ---
            # Pitch
            w, x, y, z = data.qpos[3:7]
            sin_p = 2 * (w * y - z * x)
            pitch_rad = np.arcsin(np.clip(sin_p, -1, 1))
            
            if is_first_step:
                pitch_vel = 0.0
                prev_pitch = pitch_rad
                is_first_step = False
            else:
                pitch_vel = (pitch_rad - prev_pitch) / dt
                prev_pitch = pitch_rad

            # Joint Data
            q_hip_l  = data.qpos[model.jnt_qposadr[hip_L_id]]
            dq_hip_l = data.qvel[model.jnt_dofadr[hip_L_id]]
            q_knee_l = data.qpos[model.jnt_qposadr[knee_L_id]]
            dq_knee_l = data.qvel[model.jnt_dofadr[knee_L_id]]
            
            # (Assume symmetry for Right leg sensors for simplicity in PD loop)
            
            # --- 2. GENERATE GAIT TARGETS ---
            target_hip_l, target_hip_r, target_knee_l, target_knee_r = walker.update(dt, WALK_ENABLED)

            # --- 3. BALANCE CONTROL (PID) ---
            # The balance loop runs INDEPENDENTLY of the gait
            gain_scale = min(data.time / 1.0, 1.0)
            
            error = pitch_rad - TARGET_PITCH
            if gain_scale == 1.0:
                pitch_integral += error * dt
                limit = MAX_I_TERM / BALANCE_KI
                pitch_integral = np.clip(pitch_integral, -limit, limit)
            
            # If walking, we might need a slight forward lean to help momentum
            # But for reaction wheels, 0 is usually best.
            
            wheel_torque = gain_scale * (BALANCE_KP * error + 
                                         BALANCE_KI * pitch_integral + 
                                         BALANCE_KD * pitch_vel)

            # --- 4. LEG CONTROL (PD Tracking) ---
            # Left Leg
            t_hip_l = -HIP_KP * (q_hip_l - target_hip_l) - HIP_KD * dq_hip_l
            t_knee_l = -KNEE_KP * (q_knee_l - target_knee_l) - KNEE_KD * dq_knee_l
            
            # Right Leg (Read right sensors properly)
            # For brevity, we assume standard PID logic here.
            # In full code, we'd read q_hip_r etc.
            # Here we just apply to the motor with assumed local feedback
            # Note: For accurate tracking we need Right Leg Sensors:
            q_hip_r = data.qpos[model.jnt_qposadr[model.joint("hip_R").id]]
            dq_hip_r = data.qvel[model.jnt_dofadr[model.joint("hip_R").id]]
            q_knee_r = data.qpos[model.jnt_qposadr[model.joint("knee_R").id]]
            dq_knee_r = data.qvel[model.jnt_dofadr[model.joint("knee_R").id]]
            
            t_hip_r = -HIP_KP * (q_hip_r - target_hip_r) - HIP_KD * dq_hip_r
            t_knee_r = -KNEE_KP * (q_knee_r - target_knee_r) - KNEE_KD * dq_knee_r

            # --- 5. APPLY ---
            data.ctrl[ids['hip_motor_L']]   = t_hip_l / GEAR_HIP
            data.ctrl[ids['knee_motor_L']]  = t_knee_l / GEAR_KNEE
            data.ctrl[ids['wheel_motor_L']] = wheel_torque / GEAR_WHEEL
            
            data.ctrl[ids['hip_motor_R']]   = t_hip_r / GEAR_HIP
            data.ctrl[ids['knee_motor_R']]  = t_knee_r / GEAR_KNEE
            data.ctrl[ids['wheel_motor_R']] = wheel_torque / GEAR_WHEEL # Both wheels help balance

            # --- 6. STEP ---
            mujoco.mj_step(model, data)
            viewer.sync()
            
            if time_until_next := model.opt.timestep - (time.time() - step_start):
                if time_until_next > 0: time.sleep(time_until_next)

    listener.stop()

if __name__ == "__main__":
    main()