import numpy as np
import matplotlib.pyplot as plt
import torch
from ppo_marketplace_env import PPOMarketplaceEnv
from ppo_agent import PPOAgent


def evaluate_ppo_agent(model_path="ppo_model.pth", episodes=100, render=True, device='cpu'):
    env = PPOMarketplaceEnv()

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_scale = env.action_space.high

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        continuous=True,
        action_scale=action_scale,
        device=device
    )
    agent.load(model_path)
    print(f"Loaded PPO model from {model_path}")

    rewards = []
    revenues = []
    marketing_spends = []
    prices = []
    demands = []
    competitor_prices = []
    satisfactions = []

    print(f"\nEvaluating PPO agent on PPOMarketplaceEnv for {episodes} episodes...")

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        ep_prices = []
        ep_demands = []
        ep_competitor_prices = []
        ep_marketing = []
        ep_revenues = []
        ep_satisfactions = []
        done = False

        while not done:
            action, _, _ = agent.get_action(state, training=False)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += reward
            ep_prices.append(info['price'])
            ep_demands.append(info['units_sold'])
            ep_competitor_prices.append(info['competitor_price'])
            ep_marketing.append(info['marketing_spend'])
            ep_revenues.append(info['revenue'])
            ep_satisfactions.append(info['satisfaction'])

            state = next_state

        rewards.append(total_reward)
        prices.append(np.mean(ep_prices))
        demands.append(np.mean(ep_demands))
        competitor_prices.append(np.mean(ep_competitor_prices))
        marketing_spends.append(np.mean(ep_marketing))
        revenues.append(np.mean(ep_revenues))
        satisfactions.append(np.mean(ep_satisfactions))

    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)

    print(f"\n=== PPO Evaluation Results (PPOMarketplaceEnv) ===")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Price: ${np.mean(prices):.2f}")
    print(f"Average Marketing Spend: ${np.mean(marketing_spends):.2f}")
    print(f"Average Units Sold: {np.mean(demands):.1f}")
    print(f"Average Customer Satisfaction: {np.mean(satisfactions):.2f}/10")
    print(f"Best Episode Reward: {max(rewards):.2f}")
    print(f"Worst Episode Reward: {min(rewards):.2f}")

    if render:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        fig.suptitle('PPO Agent Evaluation — PPOMarketplaceEnv', fontsize=15)

        axes[0, 0].plot(rewards, color='tab:blue')
        axes[0, 0].set_title('Total Reward per Episode')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)

        axes[0, 1].plot(prices, label='Agent Price', color='tab:green')
        axes[0, 1].plot(competitor_prices, label='Competitor Price', alpha=0.6, color='tab:orange')
        axes[0, 1].set_title('Prices')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Price ($)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        window = max(5, episodes // 20)
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        padded = np.concatenate([np.full(window - 1, np.nan), moving_avg])
        axes[0, 2].plot(padded, color='tab:red')
        axes[0, 2].axhline(y=np.mean(rewards), color='k', linestyle='--', label=f'Mean: {np.mean(rewards):.1f}')
        axes[0, 2].set_title('Moving Average Reward')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Avg Reward')
        axes[0, 2].legend()
        axes[0, 2].grid(True)

        axes[1, 0].plot(marketing_spends, color='tab:purple')
        axes[1, 0].set_title('Marketing Spend per Episode')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Spend ($)')
        axes[1, 0].grid(True)

        axes[1, 1].hist(rewards, bins=20, edgecolor='black', color='tab:blue', alpha=0.7)
        axes[1, 1].axvline(x=np.mean(rewards), color='red', linestyle='--', label=f'Mean: {np.mean(rewards):.0f}')
        axes[1, 1].set_title('Reward Distribution')
        axes[1, 1].set_xlabel('Total Reward')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        axes[1, 2].plot(satisfactions, color='tab:cyan')
        axes[1, 2].set_title('Customer Satisfaction per Episode')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Satisfaction (0–10)')
        axes[1, 2].set_ylim(0, 10)
        axes[1, 2].grid(True)

        plt.tight_layout()
        plt.savefig('ppo_evaluation_results.png', dpi=150)
        print("\nVisualization saved to 'ppo_evaluation_results.png'")
        plt.show()

    return rewards, prices, demands


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    rewards, prices, demands = evaluate_ppo_agent(
        model_path="ppo_model.pth",
        episodes=100,
        render=True,
        device=device
    )
