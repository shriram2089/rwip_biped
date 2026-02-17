import mujoco
import mujoco.viewer
import time

import os 
dir_path = os.path.dirname(os.path.realpath(__file__))



# Path to your corrected XML file
XML_PATH = "rwip.xml"
# XML_PATH = "rwip2.xml"

# XML_PATH = "rwip_v1.xml"

XML_PATH = "rwip_v4_KE_turn_hw.xml"

# XML_PATH = "rwip_v2_swingup.xml"



XML_PATH = "rwip_v4_KE_OC_2.xml"

XML_PATH = "rwip_v2.xml"
XML_PATH = "rwip_v3.xml"





def main():
    # 1. Load the Model
    try:
        model = mujoco.MjModel.from_xml_path(XML_PATH)
        data = mujoco.MjData(model)
        print(f"Successfully loaded {XML_PATH}")
    except ValueError as e:
        print(f"Error loading XML: {e}")
        return

    # 2. Launch the Viewer
    print("Launching viewer... Press 'Space' to pause/unpause.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        
        # Initial slight push so it doesn't just sit perfectly balanced
        # Index 1 is usually the "slide z" or "hinge y" depending on order, 
        # but manual dragging is best for testing.
        
        while viewer.is_running():
            step_start = time.time()

            # Step the physics
            mujoco.mj_step(model, data)

            # Sync changes to the viewer
            viewer.sync()

            # Maintain real-time simulation speed
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main()