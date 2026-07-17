import numpy as np
import torch
from halludet.metrics.token_metrics import (
    metric_entropy,
    metric_information_gain,
    metric_kl_divergence,
    metric_confidence_drop,
)

def test_entropy_uniform():
    V = 10
    P = torch.full((1, V), 1.0 / V)
    ent = metric_entropy(P)
    assert np.allclose(ent, np.log(V))

def test_kl_self():
    V = 5
    P = torch.tensor([[0.2, 0.1, 0.4, 0.1, 0.2]])
    kl = metric_kl_divergence(P, P)
    assert np.allclose(kl, 0.0)

def test_confidence_drop():
    P = torch.tensor([
        [0.1, 0.9],
        [0.7, 0.3],
    ])
    cd = metric_confidence_drop(P)
    assert cd[0] == 0.0
    assert np.allclose(cd[1], 0.2)

def test_information_gain():
    P_ctx = torch.tensor([[0.1, 0.9]])
    P_no_ctx = torch.tensor([[0.5, 0.5]])
    ig = metric_information_gain(P_ctx, P_no_ctx)
    assert ig[0] > 0.0
