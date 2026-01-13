import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# CONFIG & LIMITS
# =========================================================
XML_FILE = "rwip_v4_KE_1RW.xml"
GEAR_HIP, GEAR_KNEE, GEAR_WHEEL = 200.0, 200.0, 150.0

# BALANCE PID
BALANCE_KP = 900.0   
BALANCE_KD = 180.0    
BALANCE_KI = 200.0
MAX_I_TERM = 80.0  

# YAW DAMPING (Treat legs like rudders to slow the spin)
YAW_KD = 25.0       # Focus on slowing the VELOCITY of the spin
YAW_KP = 15.0       # Very weak position pull
MAX_YAW_TRQ = 15.0  

# ANTI-DRIFT (Washout)
WHEEL_VEL_GAIN = 0.0006 
MAX_DRIFT_CORR = np.radians(2.5)

# GAIT
STEP_FREQ = 1.2     # Slower is better for 10kg
STEP_AMP  = 0.18  
KNEE_LIFT = 0.22  

# MOTOR LIMITS
MAX_RPM = 7500.0 
MAX_TRQ_CHANGE = 2.0 

HIP_KP, HIP_KD   = 160.0, 12.0
KNEE_KP, KNEE_KD = 200.0, 15.0

WALK_ENABLED = False

class GaitGenerator:
    def __init__(self):
        self.phase = 0.0
    def update(self, dt, is_walking):
        if not is_walking: return 0.0, 0.0, -0.05, -0.05
        self.phase += (2 * np.pi * STEP_FREQ) * dt
        if self.phase > 2 * np.pi: self.phase -= 2 * np.pi
        h_l = STEP_AMP * np.sin(self.phase)
        h_r = STEP_AMP * np.sin(self.phase + np.pi)
        k_l = -0.1 - max(0, np.sin(self.phase)) * KNEE_LIFT
        k_r = -0.1 - max(0, np.sin(self.phase + np.pi)) * KNEE_LIFT
        return h_l, h_r, k_l, k_r

def on_press(key):
    global WALK_ENABLED
    try:
        if key == keyboard.Key.up: WALK_ENABLED = True
        elif key == keyboard.Key.down: WALK_ENABLED = False
    except: pass

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    acts = {n: model.actuator(n).id for n in ["hip_motor_L", "knee_motor_L", "wheel_motor_L", "hip_motor_R", "knee_motor_R", "wheel_motor_R"]}
    joints = {n: model.joint(n).id for n in ["hip_L", "knee_L", "hip_R", "knee_R", "wheel_joint_L"]}

    listener = keyboard.Listener(on_press=on_press); listener.start()
    walker = GaitGenerator()
    
    pitch_integral = 0.0
    prev_wheel_torque = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.85 

        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep

            # 1. STATE ESTIMATION
            w, x, y, z = data.qpos[3:7]
            pitch_rad = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
            pitch_vel = data.qvel[4]
            yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
            yaw_vel = data.qvel[5]
            dq_wheel = data.qvel[model.jnt_dofadr[joints["wheel_joint_L"]]]
            current_rpm = dq_wheel * 9.55

            # 2. TARGETS
            target_pitch = np.radians(2.0) if WALK_ENABLED else 0.0
            thl, thr, tkl, tkr = walker.update(dt, WALK_ENABLED)

            # 3. BALANCE PID
            drift_corr = np.clip(dq_wheel * WHEEL_VEL_GAIN, -MAX_DRIFT_CORR, MAX_DRIFT_CORR)
            error = pitch_rad - target_pitch + drift_corr
            pitch_integral = np.clip(pitch_integral + error * dt, -MAX_I_TERM/BALANCE_KI, MAX_I_TERM/BALANCE_KI)
            target_torque = (BALANCE_KP * error + BALANCE_KI * pitch_integral + BALANCE_KD * pitch_vel)
            
            rpm_factor = 1.0 if abs(current_rpm) < MAX_RPM else max(0, 1.0 - (abs(current_rpm)-MAX_RPM)/1000)
            wheel_torque = np.clip(target_torque, prev_wheel_torque - MAX_TRQ_CHANGE, prev_wheel_torque + MAX_TRQ_CHANGE)
            wheel_torque *= rpm_factor
            prev_wheel_torque = wheel_torque

            # 4. YAW "RUDDER" CORRECTION
            # We prioritize damping the SPIN velocity over reaching a specific heading
            if abs(np.degrees(pitch_rad)) < 12.0:
                yaw_corr = np.clip(YAW_KP * (0.0 - yaw) - YAW_KD * yaw_vel, -MAX_YAW_TRQ, MAX_YAW_TRQ)
            else:
                yaw_corr = 0.0

            def leg_pd(j_id, target, kp, kd):
                q, dq = data.qpos[model.jnt_qposadr[j_id]], data.qvel[model.jnt_dofadr[j_id]]
                return -kp * (q - target) - kd * dq

            # 5. APPLY
            data.ctrl[acts['wheel_motor_L']] = np.clip(wheel_torque / GEAR_WHEEL, -1, 1)
            data.ctrl[acts['wheel_motor_R']] = 0.0 
            
            data.ctrl[acts['hip_motor_L']] = np.clip((leg_pd(joints["hip_L"], thl, HIP_KP, HIP_KD) + yaw_corr) / GEAR_HIP, -1, 1)
            data.ctrl[acts['hip_motor_R']] = np.clip((leg_pd(joints["hip_R"], thr, HIP_KP, HIP_KD) - yaw_corr) / GEAR_HIP, -1, 1)
            data.ctrl[acts['knee_motor_L']] = np.clip(leg_pd(joints["knee_L"], tkl, KNEE_KP, KNEE_KD) / GEAR_KNEE, -1, 1)
            data.ctrl[acts['knee_motor_R']] = np.clip(leg_pd(joints["knee_R"], tkr, KNEE_KP, KNEE_KD) / GEAR_KNEE, -1, 1)

            if abs(np.degrees(pitch_rad)) > 75:
                for a in acts.values(): data.ctrl[a] = 0.0

            if data.time % 0.5 < dt:
                print(f"P: {np.degrees(pitch_rad):4.1f}° | Yaw: {np.degrees(yaw):4.1f}° | RPM: {current_rpm:6.0f}")

            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.time() - step_start
            if dt > elapsed: time.sleep(dt - elapsed)

    listener.stop()

if __name__ == "__main__": main()