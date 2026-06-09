import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.advantages = []
        self.returns = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()
        self.advantages.clear()
        self.returns.clear()

    def add(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def to_tensor(self, device):
        return {
            'states': torch.tensor(np.array(self.states), dtype=torch.float32, device=device),
            'actions': torch.tensor(np.array(self.actions), dtype=torch.float32, device=device),
            'log_probs': torch.tensor(np.array(self.log_probs), dtype=torch.float32, device=device),
            'advantages': torch.tensor(np.array(self.advantages), dtype=torch.float32, device=device),
            'returns': torch.tensor(np.array(self.returns), dtype=torch.float32, device=device),
            'values': torch.tensor(np.array(self.values), dtype=torch.float32, device=device),
        }


class ActorContinous(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64, log_std_init=-0.5):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), log_std_init))

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.mean_head(x)
        return mean, self.log_std


class Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.critic_head(x)


class PPOAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        continuous=True,
        action_scale=None,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        update_epochs=10,
        mini_batch_size=64,
        device='cpu'
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.mini_batch_size = mini_batch_size
        self.continuous = continuous
        self.device = torch.device(device)

        if action_scale is not None:
            self.action_scale = torch.tensor(action_scale, dtype=torch.float32, device=self.device)
        else:
            self.action_scale = None

        self.actor = ActorContinous(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr
        )
        self.buffer = RolloutBuffer()

    def _get_distribution(self, state_t):
        mean, log_std = self.actor(state_t)
        std = torch.exp(log_std)
        return torch.distributions.Normal(mean, std)

    def get_action(self, state, training=True):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            value = self.critic(state_t).item()
            if self.continuous:
                dist = self._get_distribution(state_t)
                if training:
                    raw_action = dist.sample()
                else:
                    raw_action = dist.mean
                log_prob = dist.log_prob(raw_action).sum(dim=-1).item()
                action = raw_action.squeeze(0).cpu().numpy()
                if self.action_scale is not None:
                    action = np.clip(action, 0, self.action_scale.cpu().numpy())
            else:
                probs = self.actor(state_t)
                cat_dist = torch.distributions.Categorical(probs)
                if training:
                    action_idx = cat_dist.sample()
                else:
                    action_idx = torch.argmax(probs, dim=-1, keepdim=True)
                log_prob = cat_dist.log_prob(action_idx.squeeze(-1)).item()
                action = action_idx.item()

        return action, log_prob, value

    def compute_gae(self, last_value, done):
        rewards = self.buffer.rewards
        values = self.buffer.values
        dones = self.buffer.dones

        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                delta = rewards[t] + self.gamma * last_value * (1 - int(dones[t])) - values[t]
            else:
                next_non_terminal = 1 - int(dones[t])
                delta = rewards[t] + self.gamma * values[t + 1] * next_non_terminal - values[t]

            gae = delta + self.gamma * self.gae_lambda * (1 - int(dones[t])) * gae
            advantages[t] = gae

        returns = advantages + np.array(values)
        self.buffer.advantages = advantages.tolist()
        self.buffer.returns = returns.tolist()

    def update(self):
        data = self.buffer.to_tensor(self.device)
        states = data['states']
        actions = data['actions']
        old_log_probs = data['log_probs']
        advantages = data['advantages']
        returns = data['returns']

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = len(states)
        indices = np.arange(dataset_size)

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                batch_idx = indices[start:end]

                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]

                if self.continuous:
                    dist = self._get_distribution(batch_states)
                    new_log_probs = dist.log_prob(batch_actions).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()
                else:
                    probs = self.actor(batch_states)
                    dist = torch.distributions.Categorical(probs)
                    batch_actions_idx = batch_actions.squeeze(-1).long()
                    new_log_probs = dist.log_prob(batch_actions_idx)
                    entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(batch_states).squeeze(-1)
                value_loss = F.mse_loss(values, batch_returns)

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm
                )
                self.optimizer.step()

        self.buffer.clear()

    def save(self, path):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
