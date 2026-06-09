import numpy as np


class QLearningAgent:
    """
    Q-Learning agent for discrete state-action spaces.
    """
    
    def __init__(
        self, 
        state_space_size, 
        action_space_size, 
        learning_rate=0.1, 
        discount_factor=0.95, 
        epsilon=1.0, 
        epsilon_decay=0.995, 
        epsilon_min=0.01
    ):
        self.state_space_size = state_space_size
        self.action_space_size = action_space_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros(state_space_size + (action_space_size,))
        
    def discretize_state(self, state):
        """
        Convert continuous state to discrete indices for Q-table lookup.
        State: [demand_level, competitor_price]
        """
        demand_level = int(state[0])
        competitor_price = int(state[1] / 10)  # Discretize price into 10 bins
        return (demand_level, competitor_price)
    
    def get_action(self, state, training=True):
        """
        Choose action using epsilon-greedy policy.
        """
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.action_space_size)
        else:
            # Exploit: best action from Q-table
            discrete_state = self.discretize_state(state)
            return np.argmax(self.q_table[discrete_state])
    
    def update(self, state, action, reward, next_state, done):
        """
        Update Q-table using Q-learning update rule.
        Q(s,a) = Q(s,a) + alpha * [reward + gamma * max(Q(s',a')) - Q(s,a)]
        """
        discrete_state = self.discretize_state(state)
        discrete_next_state = self.discretize_state(next_state)
        
        current_q = self.q_table[discrete_state][action]
        
        if done:
            max_next_q = 0
        else:
            max_next_q = np.max(self.q_table[discrete_next_state])
        
        # Q-learning update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        self.q_table[discrete_state][action] = new_q
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, filename):
        """Save Q-table to file."""
        np.save(filename, self.q_table)
    
    def load(self, filename):
        """Load Q-table from file."""
        self.q_table = np.load(filename)
