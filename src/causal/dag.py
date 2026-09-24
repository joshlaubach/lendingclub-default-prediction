"""Hypothesized causal DAG for PD drivers.

This is a documentation/visualization utility, not a causal-inference engine --
the DAG encodes assumptions that the propensity-matching mini-project
(src/causal/propensity_matching.py) and the fairness audit (src/fairness/)
both lean on when interpreting correlational findings.
"""

from __future__ import annotations

import networkx as nx

# (source, target, is_latent). is_latent marks unobserved-confounder edges.
# drawn dashed when rendered.
EDGES = [
    ("emp_length", "annual_inc", False),
    ("annual_inc", "dti", False),
    ("annual_inc", "default", False),
    ("dti", "default", False),
    ("earliest_cr_line_age", "fico_range_low", False),
    ("fico_range_low", "default", False),
    ("inq_last_6mths", "default", False),
    ("unobserved_credit_need", "inq_last_6mths", True),
    ("unobserved_credit_need", "default", True),
]

NODE_NOTES = {
    "emp_length": "Borrower-reported employment tenure (at origination).",
    "annual_inc": "Borrower-reported income. Both a mediator of emp_length's "
    "effect on dti, and a plausible direct cause of default (income cushion).",
    "dti": "Debt-to-income ratio. Hypothesized primary channel from income "
    "stability to repayment stress.",
    "earliest_cr_line_age": "Credit history length, derived from "
    "earliest_cr_line. Hypothesized driver of fico_range_low rather than an "
    "independent risk factor.",
    "fico_range_low": "Credit bureau score. Likely itself a proxy/aggregate "
    "of underlying repayment behavior, not a root cause.",
    "inq_last_6mths": "Recent credit inquiries.",
    "unobserved_credit_need": "Latent confounder: financial distress "
    "increases both credit-seeking (inquiries) and default risk. Not "
    "observed in the data. This is why inq_last_6mths -> default is "
    "flagged as confounded correlation, not a clean causal estimate.",
    "default": "Target: charged off within the 24-month performance window.",
}


def build_dag() -> nx.DiGraph:
    g = nx.DiGraph()
    for node, note in NODE_NOTES.items():
        g.add_node(node, note=note)
    for src, dst, latent in EDGES:
        g.add_edge(src, dst, latent=latent)
    return g
