"""Regression: ObserverAdamW must score the returned, optimized vector."""
from unittest.mock import patch
import numpy as np
from math_toolkit.optimization import ObserverAdamW


def test_combination_scores_optimized_theta_not_input_snapshot():
    obs = ObserverAdamW(observer_tuning=False, verbose=False, max_iter=2)
    X = np.array([[1.0]])
    y = np.array([2.0])
    theta = np.array([0.0])
    cost = lambda v, *_: float((v[0] - 2.0) ** 2)
    grad = lambda v, *_: 2.0 * (v - 2.0)
    with patch('math_toolkit.optimization.observer_tuning.AdamW.optimize',
               return_value=np.array([2.0])):
        result = obs._test_combination({}, X, y, theta, cost, grad)
    assert result == 0.0
    assert theta[0] == 0.0
