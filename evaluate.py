import numpy as np
import torch
from collections import defaultdict


def run_evaluation(args, venv, levels, model):
    """Play episodes with the saved policy (no training) and print per-level results.
    Uses exactly the training env stack, so numbers compare with the TensorBoard curves."""
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.load(args.load_path, env=venv, device=device)
    unique_levels = sorted(set(levels))
    quota = -(-args.eval // len(unique_levels))                 # episodes per level
    counts = defaultdict(int)
    results = defaultdict(list)                                 # (level, "full"|"custom") -> rows
    obs = venv.reset()
    while any(counts[lvl] < quota for lvl in unique_levels):
        actions, _ = model.predict(obs, deterministic=args.deterministic)
        obs, _, dones, infos = venv.step(actions)
        for info, done in zip(infos, dones):
            level = info.get("level")
            if not done or "episode" not in info or counts[level] >= quota:
                continue
            counts[level] += 1
            kind = "full" if info.get("start", "full") == "full" else "custom"
            results[(level, kind)].append((float(info.get("levelCleared", 0) > 0),
                                           info["episode"]["r"], info["episode"]["l"]))

    mode = "deterministic" if args.deterministic else "stochastic (same as training)"
    print(f"\nEvaluation of {args.load_path}: {mode}")
    print(f"{'level':<22}{'start':<8}{'episodes':>9}{'clear rate':>12}{'mean reward':>13}{'mean length':>13}")
    for (level, kind), rows in sorted(results.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        arr = np.array(rows, dtype=np.float64)
        print(f"{str(level):<22}{kind:<8}{len(arr):>9}{arr[:, 0].mean():>12.2f}"
              f"{arr[:, 1].mean():>13.1f}{arr[:, 2].mean():>13.0f}")
