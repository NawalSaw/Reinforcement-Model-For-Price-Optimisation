# AI Marketplace - Reinforcement Learning for Dynamic Pricing

This project implements a reinforcement learning system for dynamic pricing optimization in a marketplace setting.

## Overview

The RL agent learns to set optimal prices for products in a marketplace to maximize revenue. The agent uses Q-learning to learn from customer demand patterns and adjust pricing strategies accordingly.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Train the agent:
```bash
python train.py
```

Evaluate the trained agent:
```bash
python evaluate.py
```

## Project Structure

- `marketplace_env.py` - Custom Gym environment for the marketplace simulation
- `q_learning_agent.py` - Q-learning agent implementation
- `train.py` - Training script
- `evaluate.py` - Evaluation script with visualization
