# Vision-Language-Action Robot Navigation

An educational prototype for learning navigation actions from rendered MiniGrid observations and natural-language missions. Frozen CLIP image and text embeddings are concatenated and passed to a small PyTorch action classifier trained on shortest-path demonstrations.

## Setup
Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
python main.py --episodes 20 --epochs 30 --eval-episodes 10
```

The first run downloads pretrained CLIP weights. CPU execution is supported but may be slow.

## Method
- Generate expert trajectories with breadth-first search over position and orientation.
- Encode the rendered RGB image and mission with CLIP.
- Train an MLP using cross-entropy to predict left, right or forward.
- Evaluate action accuracy on held-out expert trajectories and closed-loop goal-reaching success using separate seeds.

## Limitations and status
This is a starter implementation, not a trained or validated research checkpoint. The empty-room task uses a fixed mission and full rendered observations, so it does not establish language grounding or generalization to different instructions. No physical robot is involved. Results must be measured by running the experiment; no performance claims are made here.

## References
- CLIP: https://github.com/openai/CLIP
- MiniGrid: https://github.com/Farama-Foundation/Minigrid
