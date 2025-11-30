# src/visualize/tree.py
import matplotlib.pyplot as plt
from sklearn import tree as sktree

def plot_tree_rules(tp, out_svg):
    clf = tp.sklearn_tree()
    feature_names = tp.export_feature_names()
    class_names = [str(c) for c in tp._labeler.classes_]
    plt.figure(figsize=(22,12))
    sktree.plot_tree(clf, feature_names=feature_names, class_names=class_names,
                     filled=True, rounded=True, impurity=False, proportion=True,
                     max_depth=clf.get_params()["max_depth"])
    plt.tight_layout(); plt.savefig(out_svg); plt.close()
