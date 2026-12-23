"""Compile the GNN compatibility factor into a finite Cartesian chain."""
from itertools import product
import math


CONNECTIONS = ["x>x", "x>y_harmony", "x>y_melody"]
EQUATIONS = [
    "prior_joint[h,m] = normalize(prior_harmony[h] * prior_melody[m] * compatibility[h,m])",
    "transition_joint[h,m,h0,m0] = normalize(transition_harmony[h,h0] * transition_melody[m,m0] * compatibility[h,m])",
    "x[1] ~ Categorical(prior_joint)",
    "x[t] ~ DiscreteTransition(x[t-1], transition_joint)",
    "y_harmony[t] ~ Categorical(emission_harmony[:,h(x[t])])",
    "y_melody[t] ~ Categorical(emission_melody[:,m(x[t])])",
]


def normalize(values):
    total = sum(values)
    return [value / total for value in values]


def compile_pair(config, harmony, melody):
    h_labels = harmony["labels"]
    m_labels = melody["labels"]
    if set(config) != {"harmony_labels", "melody_labels", "compatibility"}:
        raise ValueError("Unexpected coupling parameter")
    if config["harmony_labels"] != h_labels or config["melody_labels"] != m_labels:
        raise ValueError("Coupling labels must match the ordered submodel labels")

    weights = config["compatibility"]
    pairs = list(product(range(len(h_labels)), range(len(m_labels))))
    if len(pairs) > 100:
        raise ValueError("The coupled model supports at most 100 Cartesian states")
    if len(weights) != len(h_labels) or any(len(row) != len(m_labels) for row in weights):
        raise ValueError("Invalid chord and melody compatibility axes")
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 1e-8 <= v <= 1e8
           for row in weights for v in row):
        raise ValueError("Compatibility weights must be positive and between 1e-8 and 1e8")

    def emission(hcue, mcue, h, m):
        a = 1 if hcue is None else harmony["emission"][hcue - 1][h]
        b = 1 if mcue is None else melody["emission"][mcue - 1][m]
        return a * b

    prior = normalize([harmony["prior"][h] * melody["prior"][m] * weights[h][m] for h, m in pairs])
    columns = [normalize([
        harmony["transition"][h][previous_h] * melody["transition"][m][previous_m] * weights[h][m]
        for h, m in pairs
    ]) for previous_h, previous_m in pairs]
    likelihoods = [
        [emission(hcue, mcue, h, m) for h, m in pairs]
        for hcue, mcue in zip(harmony["cues"], melody["cues"], strict=True)
    ]
    return pairs, {
        "prior": prior,
        "transition": [list(row) for row in zip(*columns, strict=True)],
        "emission": [[emission(a + 1, b + 1, h, m) for h, m in pairs] for a, b in pairs],
        "cues": [None] * len(likelihoods),
        "likelihoods": likelihoods,
    }


def marginalize(pairs, distributions, axis, size):
    return [
        [sum(probability for pair, probability in zip(pairs, row, strict=True) if pair[axis] == i)
         for i in range(size)]
        for row in distributions
    ]
