import numpy as np

def simulate_mdp(P, R, policy, start_state, terminal_states, gamma, num_episodes, max_steps, seed=42):
    """
    Simulate episodes in an MDP and compute discounted returns.
    
    Args:
        P: Transition probabilities, shape (n_states, n_actions, n_states)
        R: Rewards, shape (n_states, n_actions, n_states)
        policy: Stochastic policy, shape (n_states, n_actions)
        start_state: Initial state for each episode
        terminal_states: List of terminal state indices
        gamma: Discount factor
        num_episodes: Number of episodes to simulate
        max_steps: Maximum steps per episode
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (episode_returns, average_return)
    """
    rng=np.random.default_rng(seed=seed)
    n_state,n_action,_=P.shape
    ep_return=[]
    terminal=set(terminal_states)
    avg=0.0
    for _ in range(num_episodes):
        total_reward=0.0
        t=0
        curr=start_state
        for itr in range(max_steps):
            if curr in terminal:
                break
            action=rng.choice(n_action,p=policy[curr])
            next_state=rng.choice(n_state,p=P[curr,action])
            r=R[curr,action,next_state]
            total_reward+=(gamma**t)*r
            curr=next_state
            t+=1
        ep_return.append(total_reward)
        avg+=total_reward
    return (ep_return,avg/num_episodes)
