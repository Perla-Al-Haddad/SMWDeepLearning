import cv2
import numpy as np
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, SubprocVecEnv
from stable_baselines3.common.atari_wrappers import ClipRewardEnv

# Import make_retro directly so we can override the render_mode
from train import make_retro 

def make_eval_env_fn(game, scenario, level_states):
    def _init():
        # 1. Explicitly request "rgb_array" to ensure venv.get_images() captures the frame
        env = make_retro(game=game, scenario=scenario, level_states=level_states, render_mode="rgb_array")
        env = ClipRewardEnv(env) 
        return env
    return _init

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to the trained .zip model")
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--scenario", default="config/scenario.json")
    args = parser.parse_args()

    level_states = ['DonutPlains1']  
    
    # Use our new eval builder function
    env_fns = [make_eval_env_fn(args.game, args.scenario, level_states)]
    
    venv = VecFrameStack(
        SubprocVecEnv(env_fns, start_method="spawn"), 
        n_stack=4
    )
    
    # 2. Add device="cpu" to silence the warning for MLP policies
    model = PPO.load(args.model, env=venv, device="cpu")
    
    obs = venv.reset()
    
    grid_radius = 6
    grid_size = (grid_radius * 2) + 1  
    elements_per_frame = grid_size * grid_size  
    
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = venv.step(action)

        # get_images() will now correctly return the RGB array
        game_frame = venv.get_images()[0]
        game_frame_bgr = cv2.cvtColor(game_frame, cv2.COLOR_RGB2BGR)
        
        latest_frame_1d = obs[0, -elements_per_frame:]
        grid_2d = latest_frame_1d.reshape((grid_size, grid_size))
        
        agent_view = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
        
        agent_view[grid_2d == 0.0] = (0, 0, 0)          # empty
        agent_view[grid_2d == 1.0] = (255, 255, 255)    # solid platforms
        agent_view[grid_2d == 0.5] = (0, 255, 0)        # items / beneficial
        agent_view[grid_2d == -1.0] = (0, 0, 255)       # enemies / danger
        agent_view[grid_radius, grid_radius] = (255, 0, 0)  # Mario
        
        agent_view_resized = cv2.resize(agent_view, (400, 400), interpolation=cv2.INTER_NEAREST)
        game_frame_resized = cv2.resize(game_frame_bgr, (400, 400), interpolation=cv2.INTER_NEAREST)
        
        cv2.imshow("Actual Game", game_frame_resized)
        cv2.imshow("Agent Grid View", agent_view_resized)

        raw_grid = infos[0].get("raw_tile_grid")
        anchor_x, anchor_y = infos[0].get("screen_anchor", (0, 0))

        overlay = game_frame_bgr.copy()  # before resizing, so pixel math matches native res
        cell_px = 16

        for gy in range(grid_size):
            dy = (gy - grid_radius) * cell_px
            for gx in range(grid_size):
                dx = (gx - grid_radius) * cell_px
                sx = int(anchor_x + dx - cell_px // 2)  # -8 to re-center (getTile adds +8 for x)
                sy = int(anchor_y + dy)
                val = int(raw_grid[gy, gx])
                cv2.rectangle(overlay, (sx, sy), (sx + cell_px, sy + cell_px), (0, 255, 255), 1)
                cv2.putText(overlay, f"{val:02X}", (sx + 1, sy + 11),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1, cv2.LINE_AA)

        overlay_resized = cv2.resize(overlay, (600, 525), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Raw Tile Overlay", overlay_resized)

        if cv2.waitKey(16) & 0xFF == ord('q'):
            break
            
    cv2.destroyAllWindows()
    venv.close()

if __name__ == "__main__":
    main()