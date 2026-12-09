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

Two experiments were conducted to investigate the effect of increasing training demonstrations and training epochs on navigation performance.

| Parameter | Experiment 1 | Experiment 2 |
|---|---:|---:|
| Training Episodes | 20 | 100 |
| Training Epochs | 30 | 100 |
| Evaluation Episodes | 10 | 30 |
| Final Training Loss | 0.7654 | 0.4895 |
| Action Prediction Accuracy | 75.61% | 72.80% |
| Navigation Success Rate | 20.00% | 16.67% |

### Results and Discussion

Increasing the training episodes and epochs reduced the final training loss by approximately 36%. However, the improvement in training loss did not translate into better action prediction accuracy or navigation success.

These observations highlight the challenges of generalization and sequential decision-making in imitation learning. Possible contributing factors include error accumulation, limited spatial representations and differences in evaluation sample sizes.

### Limitations

- Experiments were conducted in a simulated MiniGrid environment.
- The current implementation uses a fixed language instruction.
- The model has not been evaluated on physical robotic hardware.
- Further controlled experiments are required to establish the causes of performance differences.

### Future Work

- Introduce spatial and positional features.
- Evaluate different action prediction architectures.
- Introduce diverse natural-language instructions.
- Explore DAgger and reinforcement learning.
- Conduct controlled ablation studies using consistent evaluation seeds.
## Limitations and status
This is a starter implementation, not a trained or validated research checkpoint. The empty-room task uses a fixed mission and full rendered observations, so it does not establish language grounding or generalization to different instructions. No physical robot is involved. Results must be measured by running the experiment; no performance claims are made here.

## References
- CLIP: https://github.com/openai/CLIP
- MiniGrid: https://github.com/Farama-Foundation/Minigrid
