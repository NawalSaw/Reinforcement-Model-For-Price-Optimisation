# AI Marketplace - Reinforcement Learning for Dynamic Pricing

This project implements reinforcement learning systems for dynamic pricing optimization in a marketplace setting, using both **Q-learning** and **Proximal Policy Optimization (PPO)**.

## Overview

RL agents learn to set optimal prices for products in a marketplace to maximize revenue. The project explores two approaches:

- **Q-learning**: A tabular, value-based method that learns a Q-table mapping state-action pairs to expected rewards.
- **PPO (Proximal Policy Optimization)**: A policy-gradient method using a neural network to handle continuous or larger state spaces.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Q-learning

Train the agent:
```bash
python src/q_learning/train.py
```

Evaluate the trained agent:
```bash
python src/q_learning/evaluate.py
```

### PPO

Train the agent:
```bash
python src/PPO/train_ppo.py
```

Evaluate the trained agent:
```bash
python src/PPO/evaluate_ppo.py
```

## Results

### Q-learning Evaluation

![Q-learning Evaluation](https://res.cloudinary.com/dnlr9byce/image/upload/v1780974835/evaluation_results_dkmfo7.png)

### PPO Evaluation

![PPO Evaluation](https://res.cloudinary.com/dnlr9byce/image/upload/v1780974835/ppo_evaluation_results_kl3zol.png)

## Project Structure

```text
.
├── src/
│   ├── q_learning/
│   │   ├── marketplace_env.py    - Custom Gym environment
│   │   ├── q_learning_agent.py   - Q-learning agent
│   │   ├── train.py              - Training script
│   │   ├── evaluate.py           - Evaluation script
│   │   ├── evaluation_results.png
│   │   └── q_table.npy           - Trained Q-table
│   └── PPO/
│       ├── marketplace_env.py    - Custom Gym environment
│       ├── ppo_agent.py          - PPO agent implementation
│       ├── train_ppo.py          - Training script
│       ├── evaluate_ppo.py       - Evaluation script
│       ├── ppo_evaluation_results.png
│       └── ppo_model.pth         - Trained model weights
├── requirements.txt
└── README.md
```
