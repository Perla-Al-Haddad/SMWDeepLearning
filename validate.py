import cv2
import stable_retro as retro
import numpy as np
from train import SMWWarpFrame
# (Make sure your SMWWarpFrame class is defined above this)

def test_agent_vision():
    # 1. Initialize a single, non-vectorized environment
    env = retro.make(game="SuperMarioWorld-Snes-v0")
    env = SMWWarpFrame(env) 
    
    obs, info = env.reset()
    
    print("Press 'q' in the video window to quit.")
    
    while True:
        # Take a random action (or insert a specific action array)
        action = env.action_space.sample() 
        obs, reward, terminated, truncated, info = env.step(action)
        
        # 2. Prepare the frame for OpenCV
        # obs is shape (84, 84, 1). OpenCV needs (84, 84) for grayscale display.
        display_frame = obs[:, :, 0] 
        
        # 3. Scale it up so it is visible on modern monitors
        # Using INTER_NEAREST preserves the exact chunky pixels the CNN processes
        # enlarged_frame = cv2.resize(display_frame, (420, 420), interpolation=cv2.INTER_NEAREST)
        
        # 4. Render the window
        cv2.imshow("Agent Vision (84x84)", display_frame)
        
        # Wait 16ms (roughly 60fps) and check if 'q' is pressed
        if cv2.waitKey(16) & 0xFF == ord('q'):
            break
            
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_agent_vision()