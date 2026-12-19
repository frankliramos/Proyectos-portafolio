import numpy as np


def select_decision_threshold(y_val, probs, monthly_value, *, offer_cost, success_rate):
    """Maximize expected monthly net savings on validation, preferring fewer offers.

    >>> labels, values, costs = [1, 0, 1], [100, 200, 100], [10, 25, 10]
    >>> select_decision_threshold(
    ...     labels, [0.9, 0.8, 0.7], values, offer_cost=costs, success_rate=0.25
    ... )
    0.9
    >>> impact = calculate_business_impact(
    ...     labels, [1, 1, 1], values, offer_cost=costs, success_rate=0.25
    ... )
    >>> float(impact["potential_savings_monthly"])
    5.0
    """
    probs = np.asarray(probs, dtype=float)
    monthly_value = np.asarray(monthly_value, dtype=float)
    net_value = np.asarray(y_val) * monthly_value * success_rate - offer_cost
    order = np.argsort(-probs, kind="stable")
    sorted_probs = probs[order]
    # Equal scores always receive the same decision.
    end_of_group = np.r_[sorted_probs[:-1] != sorted_probs[1:], True]
    thresholds = np.r_[np.nextafter(sorted_probs[0], np.inf), sorted_probs[end_of_group]]
    savings = np.r_[0, np.cumsum(net_value[order])[end_of_group]]
    return float(thresholds[np.argmax(savings)])


def calculate_business_impact(y_test, preds, monthly_value, *, offer_cost, success_rate):
    """Net monthly savings after paying for every offer, including false positives."""
    offered = np.asarray(preds) == 1
    true_positives = offered & (np.asarray(y_test) == 1)
    revenue_at_risk = np.asarray(monthly_value)[true_positives].sum()
    total_offer_cost = np.broadcast_to(offer_cost, offered.shape)[offered].sum()
    monthly_savings = revenue_at_risk * success_rate - total_offer_cost

    return {
        "revenue_at_risk_monthly": revenue_at_risk,
        "potential_savings_monthly": monthly_savings,
        "potential_savings_annual": monthly_savings * 12,
    }
