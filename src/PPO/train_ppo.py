import numpy as np
import torch
from ppo_marketplace_env import PPOMarketplaceEnv
from ppo_agent import PPOAgent


def train_ppo_agent(
    total_timesteps=200_000,
    max_steps_per_episode=500,
    save_path="ppo_model.pth",
    device='cpu'
):
    env = PPOMarketplaceEnv()

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_scale = env.action_space.high

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        continuous=True,
        action_scale=action_scale,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        update_epochs=10,
        mini_batch_size=64,
        device=device
    )

    rewards_per_episode = []
    episode_reward = 0
    episode_num = 0
    total_steps = 0
    episode_steps = 0
    state, _ = env.reset()

    print(f"Training PPO agent on PPOMarketplaceEnv for {total_timesteps} timesteps...")

    while total_steps < total_timesteps:
        action, log_prob, value = agent.get_action(state, training=True)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        agent.buffer.add(state, action, reward, done, log_prob, value)

        episode_reward += reward
        episode_steps += 1
        total_steps += 1
        state = next_state

        if done or episode_steps >= max_steps_per_episode:
            if done:
                last_value = 0.0
            else:
                with torch.no_grad():
                    state_t = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
                    last_value = agent.critic(state_t).item()

            agent.compute_gae(last_value, done)
            agent.update()

            rewards_per_episode.append(episode_reward)
            episode_num += 1

            if episode_num % 10 == 0:
                avg_reward = np.mean(rewards_per_episode[-10:]) if len(rewards_per_episode) >= 10 else np.mean(rewards_per_episode)
                print(f"Episode {episode_num}, Total Steps: {total_steps}/{total_timesteps}, "
                      f"Avg Reward (last 10): {avg_reward:.2f}")

            episode_reward = 0
            episode_steps = 0
            state, _ = env.reset()

    agent.save(save_path)
    print(f"\nTraining complete! Model saved to {save_path}")

    return agent, rewards_per_episode


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    agent, rewards = train_ppo_agent(
        total_timesteps=200_000,
        max_steps_per_episode=500,
        save_path="ppo_model.pth",
        device=device
    )
