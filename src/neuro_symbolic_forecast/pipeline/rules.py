from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import re
from sklearn.tree import _tree
from ..models.tree_predictor import TreePredictor
from ..utils.rule_utils import ParsedRule, _parse_ohe_feature_name


def extract_rules(tp: TreePredictor) -> pd.DataFrame:
    """
    Extract leaf rules from a fitted TreePredictor into a DataFrame.
    """
    clf = tp.sklearn_tree()
    pre = tp._pipe.named_steps["pre"]
    feature_names = list(pre.get_feature_names_out()) 

    tree_ = clf.tree_
    classes = clf.classes_

    rules: List[ParsedRule] = []

    def visit(node_id: int, cond_texts: List[str], eq: Dict[int,set], neq: Dict[int,set]):
        left_id  = tree_.children_left[node_id]
        right_id = tree_.children_right[node_id]
        is_leaf = left_id == _tree.TREE_LEAF and right_id == _tree.TREE_LEAF

        if is_leaf:
            value = tree_.value[node_id][0] 
            support = int(tree_.n_node_samples[node_id])
            class_idx = int(np.argmax(value))
            pred_class = classes[class_idx]
            conf = float(value[class_idx] / (value.sum() + 1e-12))
            rules.append(ParsedRule(
                path_conditions=cond_texts.copy(),
                constraints_eq={k: set(v) for k,v in eq.items()},
                constraints_neq={k: set(v) for k,v in neq.items()},
                next_symbol=pred_class,
                support=support,
                confidence=conf,
                score=support * conf
            ))
            return

        feat_idx   = tree_.feature[node_id]
        threshold  = tree_.threshold[node_id]
        fname      = feature_names[feat_idx] 
        pos, cat   = _parse_ohe_feature_name(fname)

        # OneHot splits are (<= 0.5) vs (> 0.5)
        # left  branch: feature <= 0.5  => "s{pos} != {category}"
        # right branch: feature > 0.5   => "s{pos} == {category}"
        # accumulate constraints
        # left
        cond_l = f"{fname} <= {threshold:.3f}"
        neq_l = {k:set(v) for k,v in neq.items()}
        eq_l  = {k:set(v) for k,v in eq.items()}
        neq_l.setdefault(pos, set()).add(cat)
        # right
        cond_r = f"{fname} > {threshold:.3f}"
        neq_r = {k:set(v) for k,v in neq.items()}
        eq_r  = {k:set(v) for k,v in eq.items()}
        eq_r.setdefault(pos, set()).add(cat)

        visit(left_id,  cond_texts + [cond_l], eq_l,  neq_l)
        visit(right_id, cond_texts + [cond_r], eq_r,  neq_r)

    visit(0, [], {}, {})

    rows = []
    for r in rules:
        conds_pretty = []
        for pos in sorted(set(r.constraints_eq) | set(r.constraints_neq)):
            if pos in r.constraints_eq and len(r.constraints_eq[pos]) > 0:
                cats = sorted(r.constraints_eq[pos])
                conds_pretty.append(f"s{pos} == {{{', '.join(map(str,cats))}}}")
            elif pos in r.constraints_neq and len(r.constraints_neq[pos]) > 0:
                cats = sorted(r.constraints_neq[pos])
                conds_pretty.append(f"s{pos} ≠ {{{', '.join(map(str,cats))}}}")

        if_text = " AND ".join(conds_pretty) if conds_pretty else "(always)"
        then_text = f"NEXT = {r.next_symbol}"
        rule_text = f"IF {if_text} THEN {then_text}"

        rows.append({
            "rule": rule_text,
            "support": r.support,
            "confidence": r.confidence,
            "score": r.score,
            "next_symbol": r.next_symbol,
            "eq_constraints": r.constraints_eq,
            "neq_constraints": r.constraints_neq,
        })

    df = pd.DataFrame(rows).reset_index(drop=True)
    return df




