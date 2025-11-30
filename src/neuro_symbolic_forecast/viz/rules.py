# src/visualize/rules.py
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List
import pandas as pd

from sklearn import tree as sktree
from ..utils.rule_utils import compute_position_usage_from_text, compute_rule_lag_depths_from_text

def plot_tree_rules(tp, out_svg):
    clf = tp.sklearn_tree()
    feature_names = tp.export_feature_names()
    class_names = [str(c) for c in tp._labeler.classes_]
    plt.figure(figsize=(22,12))
    sktree.plot_tree(clf, feature_names=feature_names, class_names=class_names,
                     filled=True, rounded=True, impurity=False, proportion=True,
                     max_depth=clf.get_params()["max_depth"])
    plt.tight_layout(); plt.savefig(out_svg); plt.close()


def plot_rule_grid(
    rules_df: pd.DataFrame,
    window_size: int,
    top_k: int = 5,
    figsize=(12, 1.2),
    cell_w: float = 1.0,
    cell_h: float = 0.8,
    title: str | None = "Top Rules (by support × confidence)",
    save_path: str | None = None,
    show: bool = True,
):
    """
    Draws a grid: rows = rules, columns = s1..sW + NEXT + METRICS.
    """
    df = rules_df.head(top_k).copy()
    R = len(df)
    W = int(window_size)
    if R == 0:
        raise ValueError("No rules to plot.")

    n_cols = W + 2  # s1..sW, NEXT, METRICS
    f_w = n_cols * cell_w
    f_h = max(2.5, R * cell_h + 1.5)
    plt.figure(figsize=(f_w, f_h))

    ax = plt.gca()
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, R)

    for i in range(R):
        y0 = R - 1 - i 
        row = df.iloc[i]
        eq  = row["eq_constraints"]
        neq = row["neq_constraints"]
        conf = float(row["confidence"])

        # s1..sW columns
        for j in range(1, W + 1):
            x0 = j - 1
            text = "any"
            face = (0.92, 0.92, 0.92)

            if j in eq and len(eq[j]) > 0:
                cats = sorted(list(eq[j]))
                text = ",".join(map(str, cats))
                face = (0.80, 0.92, 1.0)  # equality color
            elif j in neq and len(neq[j]) > 0:
                cats = sorted(list(neq[j]))
                text = f"≠{','.join(map(str, cats))}"
                face = (0.95, 0.95, 0.80)  # inequality color

            rect = plt.Rectangle((x0, y0), 1, 1,
                                 facecolor=face,
                                 edgecolor="0.8")
            ax.add_patch(rect)

            text_wrapped = wrap_text(text, max_chars=8)
            ax.text(x0 + 0.5, y0 + 0.5, text_wrapped,
                    ha="center", va="center", fontsize=9)

        # NEXT column (predicted symbol), opacity is confidence
        xN = W
        rect = plt.Rectangle(
            (xN, y0), 1, 1,
            facecolor=(0.85, 1.0, 0.85),
            edgecolor="0.8",
            alpha=conf
        )
        ax.add_patch(rect)
        ax.text(xN + 0.5, y0 + 0.5, str(row["next_symbol"]),
                ha="center", va="center", fontsize=10, fontweight="bold")

        # METRICS column (support + confidence text)
        xM = W + 1
        rect = plt.Rectangle(
            (xM, y0), 1, 1,
            facecolor=(0.95, 0.95, 0.95),
            edgecolor="0.8"
        )
        ax.add_patch(rect)
        ax.text(xM + 0.5, y0 + 0.35,
                f"sup={row['support']}",
                ha="center", va="center", fontsize=8, color="0.25")
        ax.text(xM + 0.5, y0 + 0.70,
                f"conf={conf:.2f}",
                ha="center", va="center", fontsize=8, color="0.25")

    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(
        [f"s{j}" for j in range(1, W + 1)] + ["NEXT", "METRICS"]
    )
    ax.set_yticks([])

    if title:
        plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()


def wrap_text(text: str, max_chars: int = 8) -> str:
    """
    Wrap comma-separated text (possibly starting with '≠') into multiple lines
    so that each line stays inside a grid cell
    """
    if len(text) <= max_chars:
        return text

    head = ""
    body = text
    if text.startswith("≠"):
        head = "≠"
        body = text[1:]

    # Split categories
    parts = body.split(",")

    lines = []
    current = []

    for p in parts:
        candidate = ",".join(current + [p])
        if len(candidate) > max_chars and current:
            lines.append(",".join(current))
            current = [p]
        else:
            current.append(p)

    if current:
        lines.append(",".join(current))

    if head:
        lines[0] = head + lines[0]

    return "\n".join(lines)



def plot_rule_lag_depth_distribution_from_text(
    rules_df: pd.DataFrame,
    window_size: int,
    text_col: str = "rule",
    title: str = "Rule temporal depth (earliest position used)",
    save_path: str | None = None,
    show: bool = True
):
    """
    Histogram of rule 'depth', which is lowest s_k index used in each rule,
    assuming s1 is the furthest back in time and s_window_size is most recent.
    """
    depth_df = compute_rule_lag_depths_from_text(rules_df, text_col=text_col)
    depths = depth_df["depth_lag"].values

    plt.figure(figsize=(7, 4))
    bins = np.arange(0, window_size + 2) - 0.5
    plt.hist(depths, bins=bins, edgecolor="black", alpha=0.7)

    plt.xticks(range(0, window_size + 1))
    plt.xlabel("Earliest position index used in rule")
    plt.ylabel("Number of rules")
    plt.title(title)
    plt.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()



def plot_rule_position_usage_distribution(
    rules_df: pd.DataFrame,
    window_size: int,
    text_col: str = "rule",
    support_col: str | None = None,
    use_weighted: bool = False,
    title: str = "Overall position usage in rules",
    save_path: str | None = None,
    show: bool = True
):
    """
    Bar plot of how often each position s_k is used across all rules.
    If use_weighted=True and support_col is given/exists, bars use the
    support-weighted counts instead of raw counts.
    """
    df_pos = compute_position_usage_from_text(
        rules_df,
        window_size=window_size,
        text_col=text_col,
        support_col=support_col
    )

    y_col = "weighted" if use_weighted else "count"
    y = df_pos[y_col].values
    x = df_pos["position"].values

    plt.figure(figsize=(8, 4))
    plt.bar(x, y, width=0.8, edgecolor="black")
    plt.xlabel("Position index (1 = furthest back, 6 = most recent)")
    plt.ylabel("Support-weighted count" if use_weighted else "Count")
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.3)

    plt.xticks(x)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    return df_pos