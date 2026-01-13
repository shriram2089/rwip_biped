import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# =========================================================
# TUNING
# =========================================================
XML_FILE = "rwip_v4_KE_1RW_2.xml"
GEAR_HIP, GEAR_KNEE, GEAR_WHEEL = 200.0, 200.0, 150.0

BALANCE_KP, BALANCE_KD, BALANCE_KI = 900.0, 180.0, 200.0
# YAW DAMPING: Using legs like rudders
YAW_KP, YAW_KD = 40.0, 15.0 

HIP_KP, HIP_KD = 160.0, 12.0
KNEE_KP, KNEE_KD = 200.0, 15.0

WALK_ENABLED = False

class GaitGenerator:
    def __init__(self):
        self.phase = 0.0
    def update(self, dt, is_walking):
        if not is_walking: return 0.0, 0.0, -0.05, -0.05
        self.phase += (2 * np.pi * 1.2) * dt
        h_l = 0.18 * np.sin(self.phase)
        h_r = 0.18 * np.sin(self.phase + np.pi)
        k_l = -0.1 - max(0, np.sin(self.phase)) * 0.22
        k_r = -0.1 - max(0, np.sin(self.phase + np.pi)) * 0.22
        return h_l, h_r, k_l, k_r

def on_press(key):
    global WALK_ENABLED
    if key == keyboard.Key.up: WALK_ENABLED = True
    elif key == keyboard.Key.down: WALK_ENABLED = False

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    acts = {n: model.actuator(n).id for n in ["hip_motor_L", "knee_motor_L", "wheel_motor_L", "hip_motor_R", "knee_motor_R"]}
    joints = {n: model.joint(n).id for n in ["hip_L", "knee_L", "hip_R", "knee_R", "wheel_joint_L"]}

    listener = keyboard.Listener(on_press=on_press); listener.start()
    walker = GaitGenerator()
    pitch_i = 0.0
    prev_trq = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            dt = model.opt.timestep

            # 1. Sensors
            w, x, y, z = data.qpos[3:7]
            pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
            yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
            dq_w = data.qvel[model.jnt_dofadr[joints["wheel_joint_L"]]]

            # 2. Balance (Pitch)
            target_p = np.radians(2.0) if WALK_ENABLED else 0.0
            err_p = pitch - target_p + (dq_w * 0.0006) # Washout
            pitch_i = np.clip(pitch_i + err_p * dt, -0.4, 0.4)
            trq = (BALANCE_KP * err_p + BALANCE_KI * pitch_i + BALANCE_KD * data.qvel[4])
            trq = np.clip(trq, prev_trq - 2.0, prev_trq + 2.0)
            prev_trq = trq

            # 3. Yaw (Hip Rudder)
            yaw_corr = np.clip(YAW_KP * (0.0 - yaw) - YAW_KD * data.qvel[5], -15, 15)

            # 4. Leg Gait
            thl, thr, tkl, tkr = walker.update(dt, WALK_ENABLED)

            def pd(j_id, target, kp, kd):
                return -kp * (data.qpos[model.jnt_qposadr[j_id]] - target) - kd * data.qvel[model.jnt_dofadr[j_id]]

            # 5. Apply
            data.ctrl[acts['wheel_motor_L']] = np.clip(trq / 150.0, -1, 1)
            # Mix gait with yaw correction
            data.ctrl[acts['hip_motor_L']] = (pd(joints["hip_L"], thl, HIP_KP, HIP_KD) + yaw_corr) / 200.0
            data.ctrl[acts['hip_motor_R']] = (pd(joints["hip_R"], thr, HIP_KP, HIP_KD) - yaw_corr) / 200.0
            data.ctrl[acts['knee_motor_L']] = pd(joints["knee_L"], tkl, KNEE_KP, KNEE_KD) / 200.0
            data.ctrl[acts['knee_motor_R']] = pd(joints["knee_R"], tkr, KNEE_KP, KNEE_KD) / 200.0

            if data.time % 0.5 < dt:
                print(f"P: {np.degrees(pitch):.1f} | Y: {np.degrees(yaw):.1f} | RPM: {dq_w*9.55:.0f}")

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0, dt - (time.time() - step_start)))

if __name__ == "__main__": main()