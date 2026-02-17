import mujoco
import mujoco.viewer
import numpy as np
import time

XML_FILE = "central_dual_wheel_bi.xml"
XML_FILE = "rwip_v4_KE_turn.xml" # Ensure this matches your file

# -- CONFIG --
TEST_TARGET_PITCH = np.radians(10.0) # Command +10 Degrees
PITCH_KP = 2000.0
PITCH_KD = 100.0
PITCH_KI = 200.0

def get_pitch_from_quat(q):
    w, x, y, z = q
    sinp = 2 * (w * y - z * x)
    return np.arcsin(np.clip(sinp, -1, 1))

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    
    # Motor IDs
    wheel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "pitch_wheel_motor")
    
    # Lock Legs (High Damping to act as rigid statues)
    model.actuator_gainprm[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hip_motor_L"), 0] = 100
    model.actuator_gainprm[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_motor_L"), 0] = 100
    model.actuator_gainprm[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hip_motor_R"), 0] = 100
    model.actuator_gainprm[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_motor_R"), 0] = 100

    print(f"{'TIME':<6} | {'PITCH (deg)':<12} | {'HEAD POS X':<10} | {'RESULT'}")
    print("-" * 50)

    pitch_integral = 0.0
    prev_pitch = 0.0
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 1.15
        
        start_time = time.time()
        
        while viewer.is_running():
            dt = model.opt.timestep
            
            # 1. Get Pitch
            current_pitch = get_pitch_from_quat(data.qpos[3:7])
            pitch_vel = (current_pitch - prev_pitch) / dt
            prev_pitch = current_pitch

            # 2. PID to Hold Angle
            error = current_pitch - TEST_TARGET_PITCH
            pitch_integral += error * dt
            torque = PITCH_KP * error + PITCH_KI * pitch_integral + PITCH_KD * pitch_vel
            
            # 3. Apply
            data.ctrl[wheel_id] = torque
            
            # Lock Legs at 0
            data.ctrl[0:4] = 0.0 

            mujoco.mj_step(model, data)
            viewer.sync()
            
            # 4. Print Debug
            if (data.time % 0.5) < dt:
                head_x = data.qpos[0] # Root X position
                direction = "FORWARD (+X)" if head_x > 0.01 else "BACKWARD (-X)" if head_x < -0.01 else "CENTER"
                print(f"{data.time:6.2f} | {np.degrees(current_pitch):10.2f}   | {head_x:10.4f} | {direction}")

            time.sleep(dt)

if __name__ == "__main__":
    main()