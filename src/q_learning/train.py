import numpy as np
from marketplace_env import MarketplaceEnv
from q_learning_agent import QLearningAgent


def train_agent(episodes=4000, save_path="q_table.npy"):
    """
    Train the Q-learning agent on the marketplace environment.
    """
    # Initialize environment and agent
    env = MarketplaceEnv()
    
    # State space: demand_level (0-10) and competitor_price discretized (0-10)
    state_space_size = (11, 11)  # 11 demand levels, 11 price bins
    action_space_size = 101  # Prices 0-100
    
    agent = QLearningAgent(
        state_space_size=state_space_size,
        action_space_size=action_space_size,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    # Training metrics
    rewards_per_episode = []
    
    print(f"Training agent for {episodes} episodes...")
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # Choose action
            action = agent.get_action(state, training=True)
            
            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Update agent
            agent.update(state, action, reward, next_state, done)
            
            total_reward += reward
            state = next_state
        
        rewards_per_episode.append(total_reward)
        
        # Print progress
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_per_episode[-100:])
            print(f"Episode {episode + 1}/{episodes}, "
                  f"Avg Reward (last 100): {avg_reward:.2f}, "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    # Save trained Q-table
    agent.save(save_path)
    print(f"\nTraining complete! Q-table saved to {save_path}")
    
    return agent, rewards_per_episode


if __name__ == "__main__":
    agent, rewards = train_agent(episodes=4000)
