import torch

def expected_action_value(state, action, P, R, V, gamma) -> float:
    """
    Computes the expected value of taking `action` in `state` for the given MDP.
    Args:
      state: int or str, the current state
      action: str, the chosen action
      P: dict of dicts, P[s][a][s'] = prob of next state s' if a in s
      R: dict of dicts, R[s][a][s'] = reward for (s, a, s')
      V: torch.Tensor, the value function vector, indexed by state
      gamma: float, discount factor
    Returns:
      float: expected value
    """
    p_s_a=P[state][action]
    r_s_a=R[state][action]
    expected_reward=0.0
    for key,value in p_s_a.items():
      expected_reward+=value*(r_s_a[key]+gamma*V[key])
    return expected_reward.item()

