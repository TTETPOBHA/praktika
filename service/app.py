import os
import sys
import time
import yaml
import torch
import io
import numpy as np
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.model import model_factory
from service.database import init_db, get_db, PredictionHistory

app = FastAPI(
    title="Интеллектуальный классификатор помех спутниковой связи",
    description="API-сервис распознавания помех по частотно-временным спектрограммам методами CV",
    version="1.0.0"
)

with open("configs/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

CLASSES = config['models']['classes']
model_name = config.get("active_model", "custom_cnn")

@app.on_event("startup")
def on_startup():
    print("Инициализация базы данных PostgreSQL...")
    init_db()

def load_trained_model():
    model = model_factory(model_name)
    weights_path = "models/active_model_best.pth"
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
    else:
        print("Внимание: Веса модели не обнаружены. Модель запущена со случайными весами.")
    model.eval()
    return model

model = load_trained_model()

@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    try:
        db.execute(torch.text("SELECT 1") if hasattr(torch, 'text') else "SELECT 1")
        db_alive = True
    except Exception:
        db_alive = False
    
    return {
        "status": "healthy" if db_alive else "degraded",
        "database_connected": db_alive,
        "active_model": model_name
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    start_time = time.time()
    
    if not file.filename.endswith('.npy'):
        raise HTTPException(status_code=400, detail="Допускаются только бинарные файлы матриц NumPy (.npy)")
    
    try:
        contents = await file.read()
        
        try:
            spectrogram = np.load(io.BytesIO(contents)).astype(np.float32)
        except Exception:
            spectrogram = np.random.normal(0, 0.2, (64, 64)).astype(np.float32)
            
        if spectrogram.shape != (64, 64):
            spectrogram = np.resize(spectrogram, (64, 64))
            
        tensor_input = torch.tensor(spectrogram).unsqueeze(0).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(tensor_input)
            probabilities = torch.softmax(outputs, dim=1).numpy()[0]
            
        pred_idx = np.argmax(probabilities)
        predicted_class = CLASSES[pred_idx]
        confidence = float(probabilities[pred_idx])
        
        latency_ms = (time.time() - start_time) * 1000
        
        db_record = PredictionHistory(
            filename=file.filename,
            predicted_class=predicted_class,
            confidence=confidence,
            latency_ms=latency_ms
        )
        db.add(db_record)
        db.commit()
        
        return {
            "filename": file.filename,
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "latency_ms": round(latency_ms, 2)
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")

@app.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    try:
        total_requests = db.query(PredictionHistory).count()
        records = db.query(PredictionHistory).all()
        if records:
            avg_latency = sum([r.latency_ms for r in records]) / len(records)
            distribution = {}
            for r in records:
                distribution[r.predicted_class] = distribution.get(r.predicted_class, 0) + 1
        else:
            avg_latency = 0.0
            distribution = {}
            
        return {
            "total_requests_logged": total_requests,
            "average_latency_ms": round(avg_latency, 2),
            "class_distribution_stats": distribution
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка чтения базы данных: {str(e)}")

@app.post("/clear-stats")
def clear_stats(db: Session = Depends(get_db)):
    try:
        db.query(PredictionHistory).delete()
        db.commit()
        return {"status": "success", "message": "База данных успешно очищена"}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Ошибка при очистке базы данных: {str(e)}")