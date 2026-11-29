import numpy as np

def gibbs_softmax_action_selection(q_values: list, temperature: float, seed: int) -> tuple:
    """
    Perform Gibbs softmax (Boltzmann) action selection.

    Args:
        q_values: list of floats, estimated action values
        temperature: float, temperature parameter (tau > 0)
        seed: int, random seed for reproducibility

    Returns:
        tuple: (probabilities as list of floats, selected action as int)
    """
    Q_values=[q/temperature for q in q_values]
    exp=np.exp(np.array(Q_values,dtype=float))
    deno=np.sum(exp,axis=-1)
    prob=[e/deno for e in exp]
    np.random.seed(seed)
    index=np.random.choice(len(prob),p=prob)
    return (prob,index)
