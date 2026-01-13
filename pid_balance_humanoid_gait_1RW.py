import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# CONFIG & TUNING
# =========================================================
XML_FILE = "rwip_v4_KE_1RW.xml"
GEAR_HIP, GEAR_KNEE, GEAR_WHEEL = 200.0, 200.0, 150.0

# REFINED PID GAINS (Boosted Damping for 10kg Torso)
BALANCE_KP = 850.0   
BALANCE_KD = 180.0    # Massive damping to stop oscillations
BALANCE_KI = 250.0
MAX_I_TERM = 100.0  

# ANTI-DRIFT / WASHOUT TUNING
WHEEL_VEL_GAIN = 0.0006  # Gentle washout
MAX_DRIFT_CORR = np.radians(2.0) # Max 3.5 deg lean
WHEEL_DEADZONE = 15.0    # Don't correct if RPM is low (< ~150 RPM)

# LEG GAINS (PD Tracking)
HIP_KP, HIP_KD   = 150.0, 10.0
KNEE_KP, KNEE_KD = 200.0, 15.0

WALK_ENABLED = False
TARGET_PITCH = 0.0

# =========================================================
# GAIT GENERATOR
# =========================================================
class GaitGenerator:
    def __init__(self):
        self.phase = 0.0
    def update(self, dt, is_walking):
        if not is_walking: return 0.0, 0.0, -0.05, -0.05
        # Walking frequency 1.5Hz
        self.phase += (2 * np.pi * 1.5) * dt
        if self.phase > 2 * np.pi: self.phase -= 2 * np.pi
        h_l = 0.25 * np.sin(self.phase) # Hip swing
        h_r = 0.25 * np.sin(self.phase + np.pi)
        k_l = -0.1 - max(0, np.sin(self.phase)) * 0.3 # Knee lift
        k_r = -0.1 - max(0, np.sin(self.phase + np.pi)) * 0.3
        return h_l, h_r, k_l, k_r

def on_press(key):
    global WALK_ENABLED
    try:
        if key == keyboard.Key.up: 
            WALK_ENABLED = True
            print(">>> CMD: WALK MODE")
        elif key == keyboard.Key.down: 
            WALK_ENABLED = False
            print(">>> CMD: STAND MODE")
    except: pass

# =========================================================
# MAIN LOOP
# =========================================================
def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    # IDs
    acts = {n: model.actuator(n).id for n in ["hip_motor_L", "knee_motor_L", "wheel_motor_L", "hip_motor_R", "knee_motor_R", "wheel_motor_R"]}
    joints = {n: model.joint(n).id for n in ["hip_L", "knee_L", "hip_R", "knee_R", "wheel_joint_L"]}

    listener = keyboard.Listener(on_press=on_press); listener.start()
    walker = GaitGenerator()
    
    # State persistence
    pitch_integral = 0.0
    prev_wheel_torque = 0.0 # For Slew Rate Limiting

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.85 # Initial drop height

        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep

            # 1. STATE ESTIMATION
            w, x, y, z = data.qpos[3:7]
            pitch_rad = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
            pitch_vel = data.qvel[4]
            dq_wheel = data.qvel[model.jnt_dofadr[joints["wheel_joint_L"]]]

            # 2. GAIT CALC
            thl, thr, tkl, tkr = walker.update(dt, WALK_ENABLED)

            # 3. BALANCE PID + ANTI-DRIFT WASHOUT
            # Apply Deadzone to prevent jitter around zero
            if abs(dq_wheel) < WHEEL_DEADZONE:
                drift_corr = 0.0
            else:
                drift_corr = np.clip(dq_wheel * WHEEL_VEL_GAIN, -MAX_DRIFT_CORR, MAX_DRIFT_CORR)
            
            error = pitch_rad - TARGET_PITCH + drift_corr
            
            # Integral with clamp
            pitch_integral = np.clip(pitch_integral + error * dt, -MAX_I_TERM/BALANCE_KI, MAX_I_TERM/BALANCE_KI)
            
            # RAW TARGET TORQUE
            target_torque = (BALANCE_KP * error + 
                             BALANCE_KI * pitch_integral + 
                             BALANCE_KD * pitch_vel)

            # --- SLEW RATE LIMITER ---
            # Prevents sudden torque spikes (the main cause of sliding/Nan)
            # Limits change to 4.0 Nm per simulation step (8000 Nm/sec @ 0.0005dt)
            MAX_TORQUE_CHANGE = 2.0 
            wheel_torque = np.clip(target_torque, 
                                   prev_wheel_torque - MAX_TORQUE_CHANGE, 
                                   prev_wheel_torque + MAX_TORQUE_CHANGE)
            prev_wheel_torque = wheel_torque

            # SAFETY CUTOFF
            if abs(np.degrees(pitch_rad)) > 75:
                wheel_torque = 0.0
                pitch_integral = 0.0

            # 4. LEG PD CONTROLLERS
            def leg_pd(j_id, target, kp, kd):
                q = data.qpos[model.jnt_qposadr[j_id]]
                dq = data.qvel[model.jnt_dofadr[j_id]]
                return -kp * (q - target) - kd * dq

            # 5. APPLY ACTUATION
            # Balance through LEFT wheel only
            data.ctrl[acts['wheel_motor_L']] = np.clip(wheel_torque / GEAR_WHEEL, -1, 1)
            data.ctrl[acts['wheel_motor_R']] = 0.0 
            
            # Leg Actuation
            data.ctrl[acts['hip_motor_L']] = leg_pd(joints["hip_L"], thl, HIP_KP, HIP_KD) / GEAR_HIP
            data.ctrl[acts['knee_motor_L']] = leg_pd(joints["knee_L"], tkl, KNEE_KP, KNEE_KD) / GEAR_KNEE
            data.ctrl[acts['hip_motor_R']] = leg_pd(joints["hip_R"], thr, HIP_KP, HIP_KD) / GEAR_HIP
            data.ctrl[acts['knee_motor_R']] = leg_pd(joints["knee_R"], tkr, KNEE_KP, KNEE_KD) / GEAR_KNEE

            # 6. LOGGING (Every 0.5s)
            if data.time % 0.5 < dt:
                print(f"P: {np.degrees(pitch_rad):5.2f}° | RPM: {dq_wheel*9.55:7.1f} | Corr: {np.degrees(drift_corr):5.2f}° | Trq: {wheel_torque:6.1f}Nm")

            mujoco.mj_step(model, data)
            viewer.sync()
            
            elapsed = time.time() - step_start
            if dt > elapsed: time.sleep(dt - elapsed)

    listener.stop()

if __name__ == "__main__": main()