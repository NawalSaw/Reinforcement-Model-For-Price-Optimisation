import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PPOMarketplaceEnv(gym.Env):
    """
    A richer marketplace environment designed for PPO's continuous control.

    State (7-dim):
        [0] demand_level        (0-10)    – current market demand
        [1] competitor_price    (0-100)   – what the competitor is charging
        [2] seasonality         (-1..1)   – seasonal demand multiplier
        [3] market_trend        (-1..1)   – long-run trend direction
        [4] inventory           (0-1000)  – units in stock
        [5] customer_satisfaction (0-10)  – loyalty / brand perception
        [6] days_since_price_change (0-30) – recency of last price change

    Actions (2 continuous, Box):
        [0] price             (0-100)   – the price to set
        [1] marketing_spend   (0-50)    – advertising / promotion spend

    Reward:
        revenue = price * units_sold
        - marketing_spend
        + satisfaction_bonus
        - inventory_shortage_penalty
    """

    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=np.array([0, 0, -1, -1, 0, 0, 0], dtype=np.float32),
            high=np.array([10, 100, 1, 1, 1000, 10, 30], dtype=np.float32),
            dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=np.array([0, 0], dtype=np.float32),
            high=np.array([100, 50], dtype=np.float32),
            dtype=np.float32
        )

        self.demand_level = 0
        self.competitor_price = 50.0
        self.seasonality = 0.0
        self.market_trend = 0.0
        self.inventory = 500
        self.customer_satisfaction = 5.0
        self.days_since_price_change = 0
        self.last_price = 50.0
        self.current_step = 0
        self.max_steps = 500
        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.demand_level = np.random.uniform(2, 8)
        self.competitor_price = np.random.uniform(20, 80)
        self.seasonality = np.random.uniform(-0.5, 0.5)
        self.market_trend = np.random.uniform(-0.3, 0.3)
        self.inventory = np.random.uniform(300, 700)
        self.customer_satisfaction = np.random.uniform(3, 7)
        self.days_since_price_change = 0
        self.last_price = 50.0
        self.current_step = 0

        self.state = self._build_state()
        return self.state, {}

    def _build_state(self):
        return np.array([
            self.demand_level,
            self.competitor_price,
            self.seasonality,
            self.market_trend,
            self.inventory,
            self.customer_satisfaction,
            float(self.days_since_price_change),
        ], dtype=np.float32)

    def step(self, action):
        self.current_step += 1

        price = float(np.clip(action[0], 0, 100))
        marketing_spend = float(np.clip(action[1], 0, 50))
        demand_level = self.state[0]
        competitor_price = self.state[1]
        seasonality = self.state[2]
        trend = self.state[3]

        if abs(price - self.last_price) > 0.5:
            self.days_since_price_change = 0
        else:
            self.days_since_price_change = min(30, self.days_since_price_change + 1)
        self.last_price = price

        price_elasticity = max(0, 1 - (price / 100) ** 1.5)
        demand_factor = demand_level / 10
        seasonality_factor = 1 + seasonality * 0.3
        trend_factor = 1 + trend * 0.2
        competitor_advantage = max(0, 1 - (price - competitor_price) / 150)
        marketing_boost = 1 + 0.5 * (1 - np.exp(-marketing_spend / 30))

        base_demand = 200 * price_elasticity * demand_factor * seasonality_factor * trend_factor
        base_demand *= competitor_advantage * marketing_boost
        noise = np.random.normal(0, base_demand * 0.05)
        potential_demand = max(0, int(base_demand + noise))

        units_sold = min(potential_demand, int(self.inventory))

        revenue = price * units_sold
        self.inventory = max(0, self.inventory - units_sold)

        satisfaction_change = 0.0
        if price > competitor_price * 1.2:
            satisfaction_change -= 0.15
        elif price < competitor_price * 0.8:
            satisfaction_change += 0.2
        if marketing_spend > 20:
            satisfaction_change += 0.1
        if units_sold < potential_demand * 0.5:
            satisfaction_change -= 0.1
        self.customer_satisfaction = np.clip(self.customer_satisfaction + satisfaction_change, 0, 10)

        satisfaction_bonus = (self.customer_satisfaction / 10) * 200

        shortage_penalty = 0
        if potential_demand > self.inventory and self.inventory < 50:
            shortage_penalty = 100 * (1 - self.inventory / 50)

        reward = revenue - marketing_spend + satisfaction_bonus - shortage_penalty

        self.demand_level = np.clip(
            self.demand_level + np.random.uniform(-1.5, 1.5) + trend * 0.5,
            0, 10
        )

        reaction = np.clip((price - competitor_price) / 100, -1, 1)
        self.competitor_price = np.clip(
            self.competitor_price + reaction * np.random.uniform(1, 4),
            10, 100
        )

        self.seasonality = np.clip(
            self.seasonality + np.random.uniform(-0.15, 0.15),
            -1, 1
        )
        self.market_trend = np.clip(
            self.market_trend + np.random.uniform(-0.05, 0.05),
            -1, 1
        )

        self.state = self._build_state()

        terminated = self.inventory <= 0 and self.current_step > 10
        truncated = self.current_step >= self.max_steps

        info = {
            'revenue': revenue,
            'units_sold': units_sold,
            'price': price,
            'marketing_spend': marketing_spend,
            'competitor_price': competitor_price,
            'inventory': self.inventory,
            'satisfaction': self.customer_satisfaction,
            'potential_demand': potential_demand,
        }

        return self.state, reward, terminated, truncated, info

    def render(self):
        pass
