from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

def build_bagging(random_state=42):
    base_tree = DecisionTreeClassifier(max_depth=6, random_state=random_state)

    return BaggingClassifier(
        estimator=base_tree,
        n_estimators=50,
        bootstrap=True,
        oob_score=True,
        random_state=random_state
    )
