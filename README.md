# Vision-Language-Action (VLA) Robot Navigation

## Overview

This project explores a Vision-Language-Action framework for autonomous navigation in a simulated environment. It combines visual observations and natural-language instructions to predict navigation actions using a neural network.

The implementation uses pretrained CLIP encoders for multimodal feature extraction and a PyTorch-based action prediction network trained through imitation learning in the MiniGrid environment.

## Objectives

- Extract visual and textual features using CLIP.
- Combine multimodal representations for action prediction.
- Learn navigation behaviour from expert demonstrations.
- Evaluate action prediction accuracy and navigation success.
- Investigate the effect of increasing training data and epochs.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- CLIP
- MiniGrid
- Gymnasium
- NumPy
- Imitation Learning

## Model Architecture

```text
Visual Observation       Language Instruction
        |                         |
 CLIP Image Encoder       CLIP Text Encoder
        |                         |
        +------------+------------+
                     |
          Multimodal Feature Fusion
                     |
          Action Prediction Network
                     |
             Navigation Action
                     |
           Environment Interaction
```

## Methodology

### Environment Simulation

MiniGrid provides a simulated environment for navigation and interaction.

### Expert Demonstration Generation

Expert navigation demonstrations are collected to generate training examples containing observations, instructions and corresponding actions.

### Multimodal Feature Extraction

Pretrained CLIP encoders convert visual observations and textual instructions into numerical feature representations.

### Action Prediction

The extracted features are combined and passed to a neural network that predicts navigation actions.

### Model Training

The action prediction network is trained using imitation learning, where the model learns to reproduce expert actions.

### Evaluation

The model is evaluated using held-out action prediction accuracy and end-to-end navigation success rate.

## Experimental Results

Two experiments were conducted with different training configurations.

| Parameter | Experiment 1 | Experiment 2 |
|---|---:|---:|
| Training Episodes | 20 | 100 |
| Training Epochs | 30 | 100 |
| Evaluation Episodes | 10 | 30 |
| Final Training Loss | 0.7654 | 0.4895 |
| Action Prediction Accuracy | 75.61% | 72.80% |
| Navigation Success Rate | 20.00% | 16.67% |

### Experiment 1: Training Loss

| Epoch | Loss |
|---|---:|
| 1 | 1.1427 |
| 6 | 0.8781 |
| 11 | 0.7967 |
| 16 | 0.8019 |
| 21 | 0.7723 |
| 26 | 0.7756 |
| 30 | 0.7654 |

### Experiment 2: Training Loss

| Epoch | Loss |
|---|---:|
| 66 | 0.7018 |
| 71 | 0.6759 |
| 76 | 0.6458 |
| 81 | 0.6124 |
| 86 | 0.5774 |
| 91 | 0.5432 |
| 96 | 0.5117 |
| 100 | 0.4895 |

## Results and Discussion

Increasing the training demonstrations and epochs reduced the final training loss by approximately 36.05%. However, this reduction did not translate into improved action prediction accuracy or navigation success.

The first experiment achieved an action prediction accuracy of 75.61%, while the second achieved 72.80%.

These observations highlight the challenges of generalization and sequential decision-making in imitation learning. Possible contributing factors include compounding prediction errors, limited spatial representations and differences in evaluation conditions.

Further controlled experiments are required to determine the exact causes of the performance differences.

## Key Learnings

- Multimodal feature extraction using pretrained models.
- Integration of visual and language representations.
- Supervised action prediction through imitation learning.
- Differences between individual action accuracy and complete navigation success.
- Importance of generalization beyond training loss.

## Project Structure

```text
vla-robot-navigation/
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/vadithyasaisruthi/vla-robot-navigation.git
cd vla-robot-navigation
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the initial experiment:

```bash
python main.py
```

Run the extended training experiment:

```bash
python main.py --episodes 100 --epochs 100 --eval-episodes 30
```

## Limitations

- The implementation is evaluated in a simulated environment.
- The current prototype uses a fixed language instruction.
- Navigation success remains limited.
- Pretrained CLIP representations may not capture sufficient spatial information.
- Physical robotic deployment has not been evaluated.
- The experiments use different evaluation sample sizes.

## Future Improvements

- Introduce diverse natural-language instructions.
- Incorporate spatial and positional features.
- Explore alternative multimodal fusion architectures.
- Implement DAgger to address compounding errors.
- Investigate reinforcement learning for navigation.
- Integrate action-conditioned world models for predictive planning.
- Conduct controlled experiments using consistent evaluation seeds.

## Conclusion

This project provides an introductory implementation of vision-language-action learning for simulated navigation. The experimental results demonstrate the potential of multimodal representations for action prediction while highlighting the challenges of generalization and reliable sequential decision-making.

## License

MIT License.
