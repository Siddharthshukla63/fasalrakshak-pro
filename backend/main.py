"""
FasalRakshak Pro — API Server
-----------------------------
FastAPI backend:
  POST /api/analyze     : image + storage params -> full ML prediction (stored in DB)
  GET  /api/batches     : batch log
  DELETE /api/batches/{id}
  GET  /api/stats       : aggregate dashboard stats
  WS   /ws/alerts       : live push of every new analysis (critical alerts highlighted)
  GET  /                : serves frontend

Run:
  python backend/train_model.py          (first time only)
  uvicorn backend.main:app --reload
"""

import os
import json
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func

from . import vision, model
from .database import SessionLocal, Batch, init_db

app = FastAPI(title="FasalRakshak Pro API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")


# ---------------------------------------------------------------- WebSocket hub
class Hub:
    def __init__(self):
        self.clients: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, payload: dict):
        dead = []
        for ws in self.clients:
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


hub = Hub()


@app.on_event("startup")
def startup():
    init_db()
    model.load_models()


# ---------------------------------------------------------------- API
@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    commodity: str = Form(...),
    temp: float = Form(...),
    humidity: float = Form(...),
    days_stored: float = Form(...),
):
    if commodity not in ("potato", "onion", "tomato"):
        raise HTTPException(400, "commodity must be potato | onion | tomato")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(400, "empty image")

    try:
        features = vision.extract_features(image_bytes)
    except Exception:
        raise HTTPException(400, "could not read image — upload a valid photo")

    damage = vision.damage_score(features, commodity)
    report = model.predict(commodity, temp, humidity, days_stored, damage)
    report["vision_features"] = features

    # persist
    db = SessionLocal()
    try:
        row = Batch(
            commodity=commodity,
            temp=temp,
            humidity=humidity,
            days_stored=days_stored,
            damage_score=damage,
            remaining_days=report["remaining_days"],
            risk_tier=report["risk_tier"],
            estimated_loss_pct=report["estimated_loss_pct"],
            confidence=report["confidence"],
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        report["batch_id"] = row.id
    finally:
        db.close()

    await hub.broadcast({"type": "analysis", "data": report})
    return report


@app.get("/api/batches")
def batches(limit: int = 50):
    db = SessionLocal()
    try:
        rows = db.query(Batch).order_by(Batch.id.desc()).limit(limit).all()
        return [r.to_dict() for r in rows]
    finally:
        db.close()


@app.delete("/api/batches/{batch_id}")
def delete_batch(batch_id: int):
    db = SessionLocal()
    try:
        row = db.query(Batch).get(batch_id)
        if not row:
            raise HTTPException(404, "batch not found")
        db.delete(row)
        db.commit()
        return {"deleted": batch_id}
    finally:
        db.close()


@app.get("/api/stats")
def stats():
    db = SessionLocal()
    try:
        total = db.query(func.count(Batch.id)).scalar() or 0
        critical = (
            db.query(func.count(Batch.id)).filter(Batch.risk_tier == "critical").scalar() or 0
        )
        avg_loss = db.query(func.avg(Batch.estimated_loss_pct)).scalar()
        avg_remaining = db.query(func.avg(Batch.remaining_days)).scalar()
        by_commodity = dict(
            db.query(Batch.commodity, func.count(Batch.id)).group_by(Batch.commodity).all()
        )
        by_tier = dict(
            db.query(Batch.risk_tier, func.count(Batch.id)).group_by(Batch.risk_tier).all()
        )
        return {
            "total_batches": total,
            "critical_batches": critical,
            "avg_estimated_loss_pct": round(avg_loss, 1) if avg_loss else 0,
            "avg_remaining_days": round(avg_remaining, 1) if avg_remaining else 0,
            "by_commodity": by_commodity,
            "by_tier": by_tier,
        }
    finally:
        db.close()


@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket):
    await hub.connect(ws)
    try:
        while True:
            await ws.receive_text()  # keepalive pings from client
    except WebSocketDisconnect:
        hub.disconnect(ws)


# ---------------------------------------------------------------- frontend
@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
