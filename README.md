# FasalRakshak Pro 🌾

**AI-Powered Post-Harvest Spoilage Prediction & Alert System**

Built for the CII–FACE Post-Harvest Innovation Hackathon (Track 4: AI Powered Agriculture Solutions), in collaboration with IIT Guwahati Technology Incubation Centre.

India loses 30–40% of its fruits and vegetables post-harvest (~₹1.5 lakh crore/year). FasalRakshak turns a produce photo + 3 storage inputs into an actionable, bilingual decision: **kab bechna hai, aur nahi becha toh kitna nuksaan hoga.**

---

## Architecture

```
┌─────────────┐   photo + storage params   ┌──────────────────────────────┐
│  Dashboard  │ ─────────POST──────────▶   │        FastAPI Backend        │
│ (HTML/JS +  │                            │                              │
│  Chart.js)  │ ◀────JSON report────────   │  vision.py                   │
│             │                            │   HSV segmentation:          │
│  WebSocket  │ ◀───live alerts (WS)────   │   rot/brown/green/mold masks │
│  live feed  │                            │   + texture features         │
└─────────────┘                            │            │                 │
                                           │            ▼                 │
                                           │  model.py (trained ML)       │
                                           │   GradientBoostingRegressor  │
                                           │    → remaining safe days     │
                                           │   RandomForestClassifier     │
                                           │    → risk tier + confidence  │
                                           │            │                 │
                                           │            ▼                 │
                                           │  SQLite (SQLAlchemy)         │
                                           │   batch log + analytics      │
                                           └──────────────────────────────┘
```

## Tech Stack

| Layer | Tech |
|---|---|
| API | FastAPI + Uvicorn |
| ML | scikit-learn (GradientBoosting regressor: R² 0.90, MAE ~1 day · RandomForest classifier: 96.6% accuracy) |
| Computer Vision | NumPy + PIL — vectorised HSV segmentation (rot / bruising / greening / fungal masks) + texture features |
| Database | SQLite via SQLAlchemy |
| Realtime | Native WebSockets (live critical-batch alerts) |
| Frontend | Vanilla JS + Chart.js dashboard, bilingual (Hindi + English) advisories |

## Quick Start (VS Code)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the ML models (one time, ~20 seconds)
python backend/train_model.py

# 3. Run the server
uvicorn backend.main:app --reload

# 4. Open http://127.0.0.1:8000
```

> Windows note: use `pip` / `python` (not `pip3`/`python3`). If `uvicorn` isn't recognized, run `python -m uvicorn backend.main:app --reload`.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/analyze` | POST | multipart: `image`, `commodity` (potato/onion/tomato), `temp`, `humidity`, `days_stored` → full prediction report |
| `/api/batches` | GET | batch log (latest 50) |
| `/api/batches/{id}` | DELETE | remove a batch |
| `/api/stats` | GET | aggregates: totals, critical count, risk & commodity distribution |
| `/ws/alerts` | WS | live push of every new analysis |
| `/docs` | GET | auto-generated Swagger UI (FastAPI) |

Example:
```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -F "image=@potato.jpg" -F "commodity=potato" \
  -F "temp=34" -F "humidity=88" -F "days_stored=15"
```

## How the ML works

1. **Vision** (`vision.py`): the photo is downscaled and converted to HSV space (vectorised NumPy). Masks segment damage-indicative regions — near-black rot patches, brown bruising hues, green tint (potato solanine), pale desaturated fungal bloom — plus texture features (brightness variance = mottling, gradient density = shrivel/wrinkling). These collapse into a commodity-aware `damage_score ∈ [0,1]`.

2. **Prediction** (`model.py` + `train_model.py`): features `[commodity, temp, humidity, days_stored, damage_score]` feed two trained models. Training data is synthesised from post-harvest domain physics — Q10 temperature kinetics (spoilage rate doubles per +10 °C above ideal), humidity bands, chilling injury, damage acceleration — with realistic noise. **The training pipeline is production-identical: swap the synthetic generator for field-collected labelled data and retrain.**

3. **Advisory**: risk tier + classifier confidence + estimated loss % rendered as simple Hindi + English guidance ("Aloo 2 din ke andar bech do — der karne par ~40% nuksaan").

## Roadmap (production)

- Replace synthetic training data with field-collected labelled datasets (UP potato/onion cold storages)
- CNN (transfer learning, MobileNet) for visual damage — pipeline slot already isolated in `vision.py`
- IoT integration: automatic temp/humidity from cold-storage sensors
- WhatsApp bot interface for zero-app-install farmer access
- Multi-tenant SaaS dashboard for cold storage chains

## Team

FasalRakshak — Lucknow, Uttar Pradesh
