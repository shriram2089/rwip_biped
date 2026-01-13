import mujoco
import mujoco.viewer
import numpy as np
import cv2
import time
import os

os.environ["MUJOCO_GL"] = "glfw" 
os.environ["PYOPENGL_PLATFORM"] = "glx"

# =========================================================
# CONFIG
# =========================================================
XML_FILE = "rwip_v4_camera.xml"
CAMERA_NAME = "eyes"
WIDTH, HEIGHT = 640, 480 

class RobotVision:
    def __init__(self, model):
        # Create the Renderer
        self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.renderer.enable_depth_rendering()
        self.width = WIDTH
        self.height = HEIGHT
        
    def process_frame(self, data):
        # 1. Update the Scene
        self.renderer.update_scene(data, camera=CAMERA_NAME)
        
        # 2. Render RGB (Standard method)
        rgb = self.renderer.render()
        
        # 3. Render Depth (The Manual Way)
        # The Renderer class doesn't have a simple .render_depth() method in all versions.
        # We must read the pixels directly from the OpenGL context.
        depth_buffer = np.zeros((self.height, self.width), dtype=np.float32)
        
        # We access the private _mjr_context to read the depth buffer
        # rect defines the viewport (0, 0, width, height)
        rect = mujoco.MjrRect(0, 0, self.width, self.height)
        
        # mjr_readPixels(rgb, depth, rect, context)
        # We pass None for rgb because we only want depth here
        mujoco.mjr_readPixels(None, depth_buffer, rect, self.renderer._mjr_context)
        
        # OpenGL images are upside-down, so we flip them
        depth_buffer = np.flipud(depth_buffer)
        
        # MuJoCo depth is in range [0, 1]. We want meters.
        # This converts Z-buffer value to real world distance.
        # (This is a simplified projection for visualization)
        extent = self.renderer.model.stat.extent
        near = self.renderer.model.vis.map.znear * extent
        far = self.renderer.model.vis.map.zfar * extent
        
        # Avoid division by zero
        depth_meters = near / (1 - depth_buffer * (1 - near / far))
        
        return rgb, depth_meters

    def detect_red_hazard(self, rgb_image):
        # Convert to BGR for OpenCV
        img_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        
        # Red has two ranges in HSV (0-10 and 170-180)
        mask1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 70, 50]), np.array([180, 255, 255]))
        mask = mask1 + mask2
        
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        detected = False
        for cnt in contours:
            if cv2.contourArea(cnt) > 500:
                detected = True
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(img_bgr, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(img_bgr, "RAMP", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        
        return img_bgr, detected

    def visualize_depth(self, depth_map):
        # Clip to 3 meters for better contrast
        depth_clipped = np.clip(depth_map, 0, 3.0)
        norm = cv2.normalize(depth_clipped, None, 0, 255, cv2.NORM_MINMAX)
        depth_color = cv2.applyColorMap(np.uint8(norm), cv2.COLORMAP_JET)
        
        # Read center distance
        center_dist = depth_map[int(self.height/2), int(self.width/2)]
        cv2.putText(depth_color, f"{center_dist:.2f}m", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return depth_color

def main():
    model = mujoco.MjModel.from_xml_path(XML_FILE)
    data = mujoco.MjData(model)
    vision = RobotVision(model)

    # Push robot to make it slide
    data.qvel[0] = 1.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()

            if data.time % 0.05 < model.opt.timestep:
                rgb, depth = vision.process_frame(data)
                haz_img, _ = vision.detect_red_hazard(rgb)
                depth_img = vision.visualize_depth(depth)
                
                cv2.imshow("RGB", haz_img)
                cv2.imshow("Depth", depth_img)
                cv2.waitKey(1)

            elapsed = time.time() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)

if __name__ == "__main__":
    main()