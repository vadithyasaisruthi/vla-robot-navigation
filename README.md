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
## Experimental Results

The initial experiment was conducted using a pretrained CLIP model and a PyTorch-based action prediction network in the MiniGrid simulation environment.

| Evaluation Metric | Result |
|---|---:|
| Training Episodes | 20 |
| Training Epochs | 30 |
| Evaluation Episodes | 10 |
| Initial Training Loss | 1.1427 |
| Final Training Loss | 0.7654 |
| Held-out Action Prediction Accuracy | 75.61% |
| Navigation Success Rate | 20.00% |

### Observations

The reduction in training loss demonstrates that the model learns action patterns from expert demonstrations. However, the difference between action prediction accuracy and navigation success highlights the challenge of sequential decision-making and error accumulation in autonomous navigation.

### Future Improvements

- Increase the number of expert demonstrations.
- Evaluate navigation across diverse environments.
- Introduce multiple natural-language instructions.
- Compare different multimodal feature fusion strategies.
- Explore DAgger and reinforcement learning for improved navigation performance.

## Limitations and status
This is a starter implementation, not a trained or validated research checkpoint. The empty-room task uses a fixed mission and full rendered observations, so it does not establish language grounding or generalization to different instructions. No physical robot is involved. Results must be measured by running the experiment; no performance claims are made here.

## References
- CLIP: https://github.com/openai/CLIP
- MiniGrid: https://github.com/Farama-Foundation/Minigrid
