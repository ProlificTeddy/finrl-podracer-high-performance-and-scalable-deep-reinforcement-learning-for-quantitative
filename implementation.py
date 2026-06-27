import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

class ActorCriticNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCriticNetwork, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.actor = nn.Sequential(
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Linear(128, 1)

    def forward(self, state):
        shared_out = self.shared(state)
        action_probs = self.actor(shared_out)
        state_value = self.critic(shared_out)
        return action_probs, state_value

class DRLAgent:
    def __init__(self, state_dim, action_dim, gamma=0.99, lr=1e-3):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.policy = ActorCriticNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = deque(maxlen=10000)

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        action_probs, _ = self.policy(state)
        action = np.random.choice(self.action_dim, p=action_probs.detach().numpy().flatten())
        return action

    def store_transition(self, transition):
        self.memory.append(transition)

    def train(self, batch_size=32):
        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)

        _, state_values = self.policy(states)
        _, next_state_values = self.policy(next_states)

        state_values = state_values.squeeze()
        next_state_values = next_state_values.squeeze()

        targets = rewards + self.gamma * next_state_values * (1 - dones)
        critic_loss = nn.MSELoss()(state_values, targets.detach())

        action_probs, _ = self.policy(states)
        action_log_probs = torch.log(action_probs.gather(1, actions.unsqueeze(1)).squeeze())
        advantages = targets - state_values
        actor_loss = -(action_log_probs * advantages.detach()).mean()

        loss = actor_loss + critic_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

if __name__ == '__main__':
    state_dim = 5  # Example state dimension
    action_dim = 3  # Example action dimension
    agent = DRLAgent(state_dim, action_dim)

    # Generate dummy data for testing
    num_episodes = 10
    max_steps = 20

    for episode in range(num_episodes):
        state = np.random.rand(state_dim)
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state = np.random.rand(state_dim)
            reward = np.random.rand()
            done = np.random.choice([0, 1], p=[0.9, 0.1])
            agent.store_transition((state, action, reward, next_state, done))
            state = next_state
            if done:
                break
        agent.train(batch_size=16)

    print("Training complete.")