import numpy as np
import matplotlib.pyplot as plt
from marketplace_env import MarketplaceEnv
from q_learning_agent import QLearningAgent


def evaluate_agent(q_table_path="q_table.npy", episodes=1000, render=True):
    """
    Evaluate a trained agent and visualize performance.
    """
    # Initialize environment and agent
    env = MarketplaceEnv()
    
    state_space_size = (11, 11)
    action_space_size = 101
    
    agent = QLearningAgent(
        state_space_size=state_space_size,
        action_space_size=action_space_size,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.0  # No exploration during evaluation
    )
    
    # Load trained Q-table
    agent.load(q_table_path)
    print(f"Loaded Q-table from {q_table_path}")
    
    # Evaluation metrics
    rewards = []
    prices = []
    demands = []
    competitor_prices = []
    
    print(f"\nEvaluating agent for {episodes} episodes...")
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        episode_prices = []
        episode_demands = []
        episode_competitor_prices = []
        done = False
        
        while not done:
            # Choose action (no exploration)
            action = agent.get_action(state, training=False)
            
            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            total_reward += reward
            episode_prices.append(info['price'])
            episode_demands.append(info['demand'])
            episode_competitor_prices.append(info['competitor_price'])
            
            state = next_state
        
        rewards.append(total_reward)
        prices.append(np.mean(episode_prices))
        demands.append(np.mean(episode_demands))
        competitor_prices.append(np.mean(episode_competitor_prices))
    
    # Print statistics
    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    avg_price = np.mean(prices)
    avg_demand = np.mean(demands)
    
    print(f"\n=== Evaluation Results ===")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Price: {avg_price:.2f}")
    print(f"Average Demand: {avg_demand:.2f}")
    print(f"Best Episode Reward: {max(rewards):.2f}")
    print(f"Worst Episode Reward: {min(rewards):.2f}")
    
    if render:
        # Create visualizations
        fig, axes = plt.subplots(2, 3, figsize=(12, 10))
        
        # Plot 1: Rewards per episode
        axes[0, 0].plot(rewards)
        axes[0, 0].set_title('Rewards per Episode')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Revenue')
        axes[0, 0].grid(True)
        
        # Plot 2: Average price per episode
        axes[0, 2].plot(prices, label='Agent Price')
        axes[0, 2].plot(competitor_prices, label='Competitor Price', alpha=0.7)
        axes[0, 2].set_title('Average Prices per Episode')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Price')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
        
        window = 10
        moving_avg = np.convolve(rewards,
                                 np.ones(window)/window,
                                 mode='valid')
        avg_rewards = np.concatenate([np.full(window-1, np.nan), moving_avg])
        axes[0, 1].axhline(y=avg_rewards.mean(), color='r', linestyle='--', label='Average Reward')
        axes[0, 1].plot(avg_rewards)
        axes[0, 1].set_title('Moving Average Reward')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Average Reward')
        axes[0, 1].grid(True)
        
        # Plot 3: Average demand per episode
        axes[1, 0].plot(demands)
        axes[1, 0].set_title('Average Demand per Episode')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Demand')
        axes[1, 0].grid(True)
        
        # Plot 4: Reward distribution
        axes[1, 1].hist(rewards, bins=20, edgecolor='black')
        axes[1, 1].set_title('Reward Distribution')
        axes[1, 1].set_xlabel('Total Revenue')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('evaluation_results.png', dpi=150)
        print("\nVisualization saved to 'evaluation_results.png'")
        plt.show()
    
    return rewards, prices, demands


if __name__ == "__main__":
    rewards, prices, demands = evaluate_agent(episodes=200, render=True)