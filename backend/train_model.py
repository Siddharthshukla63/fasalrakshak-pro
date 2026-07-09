"""
FasalRakshak Pro — Model Training
---------------------------------
Trains two models and saves them to backend/models/:

  1. shelf_regressor.pkl : GradientBoostingRegressor -> remaining safe days
  2. risk_classifier.pkl : RandomForestClassifier    -> risk tier (0 safe .. 3 critical)

Training data is synthesised from post-harvest domain physics
(Q10 temperature kinetics, humidity bands, damage acceleration) + noise,
so the models learn a realistic, non-linear response surface.
In production this generator is replaced by field-collected labelled data —
the training pipeline stays identical.

Run:  python backend/train_model.py
"""

import numpy as np
import joblib
import os
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

RNG = np.random.default_rng(42)
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

# commodity knowledge base: ideal temp, humidity band, base shelf-life (days)
KB = {
    "potato": {"idealT": 6,  "humLo": 85, "humHi": 95, "base": 120, "ambient": 35},
    "onion":  {"idealT": 25, "humLo": 60, "humHi": 70, "base": 45,  "ambient": 45},
    "tomato": {"idealT": 12, "humLo": 85, "humHi": 95, "base": 14,  "ambient": 7},
}
COMMODITY_ID = {"potato": 0, "onion": 1, "tomato": 2}


def true_shelf_life(commodity, T, H, damage):
    """Domain-physics ground truth for total shelf life (days)."""
    kb = KB[commodity]
    near_ideal = abs(T - kb["idealT"]) <= 4
    shelf = kb["base"] if near_ideal else kb["ambient"]

    dT = T - kb["idealT"]
    if dT > 0:
        shelf *= 0.5 ** (dT / 10.0)          # Q10 kinetics: rate doubles per +10C
    if dT < -4 and commodity != "potato":
        shelf *= 0.7                          # chilling injury

    if H < kb["humLo"]:
        shelf *= max(0.35, 1 - (kb["humLo"] - H) / 100.0)
    elif H > kb["humHi"]:
        shelf *= max(0.35, 1 - (H - kb["humHi"]) / 60.0)

    shelf *= (1 - damage * 0.85)              # visual damage acceleration
    return max(0.0, shelf)


def generate_dataset(n=24000):
    X, y_days, y_tier = [], [], []
    commodities = list(KB.keys())
    for _ in range(n):
        c = commodities[RNG.integers(0, 3)]
        T = float(RNG.uniform(0, 45))
        H = float(RNG.uniform(10, 100))
        D = float(RNG.uniform(0, 120))
        damage = float(np.clip(RNG.beta(1.4, 5.0), 0, 1))   # skewed toward low damage

        shelf = true_shelf_life(c, T, H, damage)
        remaining = max(0.0, shelf - D)
        remaining_noisy = max(0.0, remaining * RNG.normal(1.0, 0.07))  # sensor/label noise

        if remaining_noisy <= 1:
            tier = 3
        elif remaining_noisy <= 3:
            tier = 2
        elif remaining_noisy <= 7:
            tier = 1
        else:
            tier = 0

        X.append([COMMODITY_ID[c], T, H, D, damage])
        y_days.append(remaining_noisy)
        y_tier.append(tier)

    return np.array(X), np.array(y_days), np.array(y_tier)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    print("Generating training dataset (24,000 samples)...")
    X, y_days, y_tier = generate_dataset()
    Xtr, Xte, ytr_d, yte_d, ytr_t, yte_t = train_test_split(
        X, y_days, y_tier, test_size=0.2, random_state=42
    )

    print("Training shelf-life regressor (GradientBoosting)...")
    reg = GradientBoostingRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9, random_state=42
    )
    reg.fit(Xtr, ytr_d)
    pred_d = reg.predict(Xte)
    print(f"  R^2  = {r2_score(yte_d, pred_d):.3f}")
    print(f"  MAE  = {mean_absolute_error(yte_d, pred_d):.2f} days")

    print("Training risk classifier (RandomForest)...")
    clf = RandomForestClassifier(n_estimators=250, max_depth=12, random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr_t)
    pred_t = clf.predict(Xte)
    print(f"  Accuracy = {accuracy_score(yte_t, pred_t):.3f}")

    joblib.dump(reg, os.path.join(MODELS_DIR, "shelf_regressor.pkl"))
    joblib.dump(clf, os.path.join(MODELS_DIR, "risk_classifier.pkl"))
    print(f"\nModels saved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
