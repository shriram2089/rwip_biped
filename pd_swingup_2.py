import mujoco
import mujoco.viewer
import numpy as np
import time

# --- CONFIGURATION ---
XML_FILE = "rwip_v2_swingup_2.xml"

# --- TUNING SECTION (THE "SLOW MOTION" CONFIG) ---

# 1. KNEE CONTROL (Hold rigid)
K_KNEE_P = 20.0
K_KNEE_D = 1.0

# 2. SWING-UP CONTROL (Gentle & Speed Limited)
# Lower gain to prevent violent acceleration
K_SWING = 0.4   
# Hard cap on torque during swing (30% power max)
MAX_SWING_TORQUE = 0.3 
# Speed Limit: If moving faster than this (rad/s), cut power to let it coast.
MAX_SWING_SPEED = 6.0

# 3. BALANCE CONTROL (Soft Catch)
# Lower P to prevent "bouncing" off the vertical
K_BAL_P = 10.0   
# Damping to absorb the arrival velocity
K_BAL_D = 0.7    

# WIDE CATCH ZONE
# Start balancing early (~28 degrees) to give the D-term time to brake
SWING_LIMIT = 0.5 

def controller(model, data, step_count):
    # READ STATE
    ankle_pos = data.qpos[0]
    ankle_vel = data.qvel[0]
    knee_pos  = data.qpos[1]
    knee_vel  = data.qvel[1]
    wheel_vel = data.qvel[2]
    
    # --------------------------
    # 1. KNEE CONTROL (Always Active)
    # --------------------------
    # Simple PD to hold the knee straight (0 degrees)
    data.ctrl[0] = (K_KNEE_P * (0 - knee_pos)) + (K_KNEE_D * (0 - knee_vel))

    # --------------------------
    # 2. ANKLE CONTROL (State Machine)
    # --------------------------
    # Wrap angle to [-pi, pi] so 0 is vertical
    wrapped_angle = (ankle_pos + np.pi) % (2 * np.pi) - np.pi
    degrees = np.degrees(wrapped_angle)
    
    mode = "SWING"
    wheel_torque = 0.0
    
    if abs(wrapped_angle) < SWING_LIMIT:
        # --- BALANCE MODE ---
        mode = "BAL  "
        # Turn Green
        model.geom('lower_leg_geom').rgba = [0.2, 0.8, 0.2, 1]
        
        # Standard PID to hold 0 degrees
        # Note: If falling "positive" angle, we push wheel "positive" to create "negative" reaction
        wheel_torque = (K_BAL_P * (0 - wrapped_angle)) + (K_BAL_D * (0 - ankle_vel))
        
    else:
        # --- SWING MODE ---
        mode = "SWING"
        # Turn Red
        model.geom('lower_leg_geom').rgba = [0.8, 0.2, 0.2, 1]
        
        # SPEED LIMITER LOGIC:
        # If we are already moving fast enough, STOP pushing.
        if abs(ankle_vel) > MAX_SWING_SPEED:
             pump_torque = 0.0
        else:
             # Energy Pumping: Push against velocity to add energy
             pump_torque = -K_SWING * ankle_vel
        
        # Clamp torque heavily so it never "kicks" too hard
        wheel_torque = np.clip(pump_torque, -MAX_SWING_TORQUE, MAX_SWING_TORQUE)

    # Apply to Wheel (Index 1)
    data.ctrl[1] = wheel_torque

    # --------------------------
    # 3. DEBUG PRINTING
    # --------------------------
    if step_count % 20 == 0:
        print(f"MODE: {mode} | "
              f"Ang: {degrees:6.1f}° | "
              f"Vel: {ankle_vel:5.2f} | "
              f"Torque: {wheel_torque:5.2f} | "
              f"WheelRPM: {wheel_vel * 9.55:6.0f}")

# --- MAIN LOOP ---
if __name__ == "__main__":
    # Load Model
    try:
        model = mujoco.MjModel.from_xml_path(XML_FILE)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"Error loading XML: {e}")
        print("Ensure 'rwip.xml' is in the same folder.")
        exit()

    print("Starting Soft-Landing Swingup...")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Initial Nudge
        data.qvel[0] = 0.1 
        step = 0
        
        while viewer.is_running():
            step_start = time.time()
            
            # Run Controller
            controller(model, data, step)
            
            # Step Physics
            mujoco.mj_step(model, data)
            
            # Render
            viewer.sync()
            step += 1

            # Real-time Sync
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)