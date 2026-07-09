"""
FasalRakshak Pro — Inference Engine
-----------------------------------
Loads trained models and produces a full prediction report:
remaining safe days, risk tier, estimated loss %, bilingual advisory.
"""

import os
import joblib
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
COMMODITY_ID = {"potato": 0, "onion": 1, "tomato": 2}
NAMES = {"potato": ("Aloo", "Potato"), "onion": ("Pyaaz", "Onion"), "tomato": ("Tamatar", "Tomato")}
TIERS = [
    ("safe", "सुरक्षित", "SAFE"),
    ("moderate", "सावधान", "MODERATE"),
    ("high", "ज़्यादा खतरा", "HIGH RISK"),
    ("critical", "अति गंभीर", "CRITICAL"),
]
IDEAL = {"potato": 6, "onion": 25, "tomato": 12}

_reg = None
_clf = None


def load_models():
    global _reg, _clf
    reg_path = os.path.join(MODELS_DIR, "shelf_regressor.pkl")
    clf_path = os.path.join(MODELS_DIR, "risk_classifier.pkl")
    if not (os.path.exists(reg_path) and os.path.exists(clf_path)):
        raise RuntimeError(
            "Models not found. Run:  python backend/train_model.py"
        )
    _reg = joblib.load(reg_path)
    _clf = joblib.load(clf_path)


def predict(commodity: str, temp: float, humidity: float, days_stored: float, damage: float) -> dict:
    if _reg is None:
        load_models()

    x = np.array([[COMMODITY_ID[commodity], temp, humidity, days_stored, damage]])
    remaining = float(max(0.0, _reg.predict(x)[0]))
    tier_id = int(_clf.predict(x)[0])
    tier_proba = _clf.predict_proba(x)[0]
    confidence = float(tier_proba[tier_id])

    key, hi_label, en_label = TIERS[tier_id]
    hi_name, en_name = NAMES[commodity]

    loss = int(min(95, round(damage * 55 + {3: 35, 2: 25, 1: 12, 0: 4}[tier_id])))
    rem_i = max(0, int(remaining))

    advisories = {
        "critical": (
            f"⚠️ {hi_name} turant becho ya alag karo — aaj-kal mein ~{loss}% nuksaan ho sakta hai.",
            f"Sell or segregate immediately — estimated ~{loss}% loss within 1 day.",
        ),
        "high": (
            f"{hi_name} {max(1, rem_i)} din ke andar bech do — der karne par ~{loss}% nuksaan.",
            f"Sell within {max(1, rem_i)} days to avoid an estimated {loss}% loss.",
        ),
        "moderate": (
            f"{hi_name} abhi theek hai, par {rem_i} din mein nikaal do. Kharab tukde alag karo, hawa-daar jagah rakho.",
            f"Condition is fair — plan sale within {rem_i} days. Remove damaged pieces, ensure ventilation.",
        ),
        "safe": (
            f"{hi_name} achhi condition mein hai — lagbhag {rem_i} din aur safe. Temperature-nami aise hi banaye rakho.",
            f"Good condition — approximately {rem_i} more safe days. Maintain current storage conditions.",
        ),
    }
    adv_hi, adv_en = advisories[key]

    tip = ""
    dT = temp - IDEAL[commodity]
    if dT > 8:
        tip = f"Temperature {temp:.0f}°C bahut zyada hai — {IDEAL[commodity]}°C ke paas laane se shelf-life kaafi badhegi."
    elif humidity > 95:
        tip = f"Nami {humidity:.0f}% zyada hai — hawa ka flow badhao, sadan (rot) tezi se failta hai."

    return {
        "commodity": commodity,
        "commodity_hi": hi_name,
        "remaining_days": round(remaining, 1),
        "risk_tier": key,
        "risk_tier_hi": hi_label,
        "risk_tier_en": en_label,
        "confidence": round(confidence, 3),
        "estimated_loss_pct": loss,
        "damage_score": round(damage, 3),
        "advisory_hi": adv_hi,
        "advisory_en": adv_en,
        "tip": tip,
    }
