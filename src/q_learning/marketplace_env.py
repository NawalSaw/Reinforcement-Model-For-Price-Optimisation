import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MarketplaceEnv(gym.Env):
    """
    A marketplace environment where an agent sets prices to maximize revenue.
    
    State: Current demand level (0-10), competitor price (0-100)
    Action: Price to set (0-100)
    Reward: Revenue based on demand and price
    """
    
    def __init__(self):
        super().__init__()
        
        # State space: [demand_level, competitor_price]
        # demand_level: 0-10 (discrete)
        # competitor_price: 0-100 (continuous)
        self.observation_space = spaces.Box(
            low=np.array([0, 0]), 
            high=np.array([10, 100]), 
            dtype=np.float32
        )
        
        # Action space: price to set (0-100)
        self.action_space = spaces.Discrete(101)  # Prices from 0 to 100
        
        # Initialize state
        self.state = None
        self.demand_level = 0
        self.competitor_price = 50
        self.current_step = 0
        self.max_steps = 1000
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Random initial state
        self.demand_level = np.random.randint(0, 11)
        self.competitor_price = np.random.uniform(20, 80)
        self.state = np.array([self.demand_level, self.competitor_price], dtype=np.float32)
        self.current_step = 0
        
        return self.state, {}
    
    def step(self, action):
        """
        Action: price to set (0-100)
        Returns: observation, reward, terminated, truncated, info
        """
        self.current_step += 1
        
        price = action
        demand_level = self.state[0]
        competitor_price = self.state[1]
        
        # Calculate demand based on price, demand level, and competitor price
        # Higher price -> lower demand
        # Higher demand level -> higher demand
        # Lower price than competitor -> higher demand
        price_factor = max(0, 1 - (price / 100))
        demand_factor = demand_level / 10
        competitor_factor = max(0, 1 - (price - competitor_price) / 100)
        
        # Base demand with some randomness
        base_demand = 100 * price_factor * demand_factor * competitor_factor
        demand = max(0, int(base_demand + np.random.normal(0, 5)))
        
        # Revenue = price * demand
        revenue = price * demand
        
        # Update state for next step
        # Demand level changes randomly (simulating market fluctuations)
        self.demand_level = np.clip(
            self.demand_level + np.random.randint(-2, 3), 
            0, 
            10
        )
        
        # Competitor adjusts price based on our price (simple reaction)
        if price > competitor_price:
            self.competitor_price = min(100, competitor_price + np.random.uniform(0, 5))
        elif price < competitor_price:
            self.competitor_price = max(0, competitor_price - np.random.uniform(0, 5))
        
        self.state = np.array([self.demand_level, self.competitor_price], dtype=np.float32)
        
        # Episode terminates after max_steps
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        info = {
            'demand': demand,
            'revenue': revenue,
            'price': price,
            'competitor_price': competitor_price
        }
        
        return self.state, revenue, terminated, truncated, info
    
    def render(self):
        pass
