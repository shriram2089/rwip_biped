import mujoco
import mujoco.viewer
import numpy as np
import time

XML_FILE = "rwip_v2_swingup_2.xml"

# --- 1. LQR MATRIX ---
K_LQR = np.array([
    [-85.142814, -24.866800, -0.009267, -26.496262, -12.224001, -0.101921],
    [-37.999678, -51.777049, -0.011881, -12.434648, -8.731132, -0.139345]
])

# *** CRITICAL FIX ***
# Zero out the last column (Wheel Velocity Gains).
# This prevents the LQR from trying to "brake" the wheel when it's spinning fast.
# We want it to use the wheel momentum, not fight it.
K_LQR[:, 5] = 0.0 

# --- 2. CONFIGURATION ---
GEAR_KNEE  = 200.0
GEAR_WHEEL = 150.0

# Angle Offset (From your previous logs, 5.6 degrees seems correct)
ANGLE_OFFSET = 5.6 * (np.pi / 180) 

# Tuning
SWING_LIMIT = 0.30   # Narrower capture zone for precision
LQR_MAX_VEL = 2.0    
K_SWING = 0.6        # Slightly stronger swing to reach top
MAX_SWING_TORQUE = 0.8 # Allow more torque during swing
MAX_SWING_SPEED = 8.0  # Allow higher RPM coasting

def controller(model, data, step_count):
    # READ STATE
    q = data.qpos[0:3]
    dq = data.qvel[0:3]
    
    # CALCULATE ANGLES
    raw_angle = (q[0] + np.pi) % (2 * np.pi) - np.pi
    corrected_angle = raw_angle - ANGLE_OFFSET
    
    mode = "SWING"
    torque_disp = 0.0
    
    # --- CONTROL SWITCHING ---
    if abs(corrected_angle) < SWING_LIMIT and abs(dq[0]) < LQR_MAX_VEL:
        # =================================================
        # MODE: LQR BALANCE
        # =================================================
        mode = "LQR  "
        model.geom('lower_leg_geom').rgba = [0.2, 0.8, 0.2, 1] 
        
        # STATE VECTOR x: [Ang, Knee, WheelPos, dAng, dKnee, dWheelVel]
        # We zero out WheelPos (x[2]) to prevent windup drift
        x = np.array([corrected_angle, q[1], 0.0, dq[0], dq[1], dq[2]])
        
        # Calculate Torque (Nm)
        u_nm = -K_LQR @ x
        
        # Scale to MuJoCo Control
        ctrl_knee  = u_nm[0] / GEAR_KNEE
        ctrl_wheel = u_nm[1] / GEAR_WHEEL
        
        data.ctrl[0] = ctrl_knee
        data.ctrl[1] = ctrl_wheel
        torque_disp = ctrl_wheel
        
    else:
        # =================================================
        # MODE: ENERGY PUMPING
        # =================================================
        mode = "SWING"
        model.geom('lower_leg_geom').rgba = [0.8, 0.2, 0.2, 1]
        
        # Knee Hold
        data.ctrl[0] = (20.0 * (0 - q[1])) + (1.0 * (0 - dq[1]))
        
        # Wheel Pumping
        if abs(dq[0]) > MAX_SWING_SPEED:
            pump = 0.0
        else:
            pump = -K_SWING * dq[0]
            
        pump = np.clip(pump, -MAX_SWING_TORQUE, MAX_SWING_TORQUE)
        
        data.ctrl[1] = pump
        torque_disp = pump

    # --- DEBUG ---
    if step_count % 20 == 0:
        print(f"MODE: {mode} | "
              f"Err: {np.degrees(corrected_angle):5.1f}° | "
              f"Vel: {dq[0]:5.2f} | "
              f"Ctrl: {torque_disp:5.4f}")

if __name__ == "__main__":
    try:
        model = mujoco.MjModel.from_xml_path(XML_FILE)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"Error: {e}")
        exit()

    print(f"Starting LQR (Wheel Damping Removed)...")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        data.qvel[0] = 0.1 
        step = 0
        while viewer.is_running():
            step_start = time.time()
            controller(model, data, step)
            mujoco.mj_step(model, data)
            viewer.sync()
            step += 1
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)