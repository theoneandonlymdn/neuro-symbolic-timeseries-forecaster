import pandas as pd
import numpy as np
from dataclasses import dataclass
import re
from typing import Dict, Any, List, Tuple


@dataclass
class ParsedRule:
    path_conditions: List[str]                  # human readable strings
    constraints_eq: Dict[int, set]  
    constraints_neq: Dict[int, set]    
    next_symbol: int | str
    support: int
    confidence: float
    score: float  

def _parse_ohe_feature_name(raw: str) -> Tuple[int,int]:
    tail = raw.split("__")[-1]
    s, cat = tail.split("_", 1)
    pos = int(s[1:])
    return pos, int(cat)

def extract_lags_from_rule_text(rule_text: str) -> list[int]:
    """
    Given a rule string like:
      'IF s11 ≠ {1, 5, 22, 23} AND s14 ≠ {1, 17, 22, 23, 30} THEN NEXT = 17'
    extract all position indices.
    """
    if "THEN" in rule_text:
        rule_text = rule_text.split("THEN", 1)[0]

    matches = re.findall(r"s(\d+)", rule_text)
    return [int(m) for m in matches]

def compute_position_usage_from_text(
    rules_df: pd.DataFrame,
    window_size: int,
    text_col: str = "rule",
    support_col: str | None = None
) -> pd.DataFrame:
    """
    Compute how often each position s_k is used
    across all rules.

    """

    # auto-detect support column if not provided
    if support_col is None:
        if "Support (#samples)" in rules_df.columns:
            support_col = "Support (#samples)"
        elif "support" in rules_df.columns:
            support_col = "support"
        else:
            support_col = None

    counts = np.zeros(window_size + 1, dtype=float)       # index k: count of s_k
    counts_weighted = np.zeros(window_size + 1, dtype=float)

    for _, row in rules_df.iterrows():
        text = str(row[text_col])
        lags = extract_lags_from_rule_text(text)
        if not lags:
            continue

        weight = float(row[support_col]) if support_col is not None else 1.0

        for k in lags:
            if 1 <= k <= window_size:
                counts[k] += 1.0
                counts_weighted[k] += weight

    positions = np.arange(1, window_size + 1)
    df_pos = pd.DataFrame({
        "position": positions,
        "count": counts[1:window_size+1],
        "weighted": counts_weighted[1:window_size+1],
    })
    return df_pos


def compute_rule_lag_depths_from_text(
    rules_df: pd.DataFrame,
    text_col: str = "rule",
    support_col: str | None = None
) -> pd.DataFrame:
    """
    For each row in rules_df, parse the rule text and compute depth_lag as the MIN lag index used (since s1 is the oldest).
    """
    # auto-detect support col if not given
    if support_col is None:
        if "Support (#samples)" in rules_df.columns:
            support_col = "Support (#samples)"
        elif "support" in rules_df.columns:
            support_col = "support"
        else:
            support_col = None

    rows = []
    for i, row in rules_df.iterrows():
        text = str(row[text_col])
        lags = extract_lags_from_rule_text(text)
        depth_lag = min(lags) if lags else 0   # <-- use MIN instead of max
        support = row[support_col] if support_col is not None else 1
        rows.append({"rule_idx": i, "depth_lag": depth_lag, "support": support})

    return pd.DataFrame(rows)