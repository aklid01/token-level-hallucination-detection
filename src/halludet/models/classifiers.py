import numpy as np
from sklearn.preprocessing import RobustScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from halludet.config import SEED

def make_scaler():
    return RobustScaler()

def add_interactions(X: np.ndarray) -> np.ndarray:
    if X.shape[1] < 2:
        return X
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    return poly.fit_transform(X)

def make_main_clf():
    gbt = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05,
        max_depth=4, subsample=0.8,
        min_samples_leaf=3, random_state=SEED
    )
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8,
        min_samples_leaf=3, class_weight="balanced",
        random_state=SEED + 1, n_jobs=-1
    )
    return VotingClassifier(
        estimators=[("gbt", gbt), ("rf", rf)],
        voting="soft"
    )

def make_type_clf():
    return GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05,
        max_depth=3, subsample=0.8,
        min_samples_leaf=2, random_state=SEED
    )
