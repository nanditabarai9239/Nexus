import os
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import timedelta
from functools import lru_cache

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from src import agent, demo
from src.database import AiCall, Dataset, ListCheck, Prediction, SessionLocal, TrainedModel, Visitor, now
from src.data_tools import chart_for_two_columns, load_csv, profile_data
from src.train_model import from_bytes, predict_list, predict_one, to_bytes, train

MAX_FILE_MB = 3  # kept small for free hosting with 512 MB of memory
MAX_DATASETS_PER_VISITOR = 5
AI_CALLS_PER_VISITOR = 15  # per day
AI_CALLS_TOTAL = 200       # per day, for the whole site
COOKIE = "nexus_visitor"

# Training uses a lot of CPU and memory, so only one runs at a time
training_lock = threading.Lock()
# Requests run in parallel: without this, several AI requests at once could all pass the daily limit
ai_limit_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    demo.setup()
    yield


app = FastAPI(title="Nexus", lifespan=lifespan)


class PredictRequest(BaseModel):
    inputs: dict


class ChartRequest(BaseModel):
    var1: str
    var2: str


class ChatMessage(BaseModel):
    role: str = Field(max_length=20)
    content: str = Field(max_length=5000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[ChatMessage] = []


# ---------- Who is asking, and which model are they using? ----------

def get_db():
    with SessionLocal() as db:
        yield db


def get_visitor(request: Request, db: Session = Depends(get_db)) -> Visitor:
    visitor_id = request.cookies.get(COOKIE)
    visitor = db.get(Visitor, visitor_id) if visitor_id else None
    if visitor is None:
        raise HTTPException(401, "Your session was not found. Please refresh the page.")
    return visitor


def get_own_model(db: Session, visitor: Visitor, model_id: int):
    """Returns the model only if it belongs to this visitor or is the shared demo."""
    model = db.get(TrainedModel, model_id)
    if model and model.dataset.visitor_id in (None, visitor.id):
        return model
    return None


def get_model(visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)) -> TrainedModel:
    if visitor.current_model_id:
        model = get_own_model(db, visitor, visitor.current_model_id)
        if model:
            return model
    return demo.find_demo_model(db)


@lru_cache(maxsize=4)
def load_pipeline(model_id: int):
    """Keeps recently used models in memory. Each new model has a new id, so this never goes stale."""
    with SessionLocal() as db:
        return from_bytes(db.get(TrainedModel, model_id).pipeline)


def use_ai_call(db: Session, visitor: Visitor):
    """Count this AI request, or refuse it if a daily limit is reached."""
    if not agent.has_api_key():
        raise HTTPException(503, "The AI assistant is not set up on this server.")
    recent = select(func.count()).select_from(AiCall).where(AiCall.created_at > now() - timedelta(days=1))
    with ai_limit_lock:
        if db.scalar(recent.where(AiCall.visitor_id == visitor.id)) >= AI_CALLS_PER_VISITOR:
            raise HTTPException(429, f"You have used your {AI_CALLS_PER_VISITOR} AI requests for today.")
        if db.scalar(recent) >= AI_CALLS_TOTAL:
            raise HTTPException(429, "The site has reached its AI limit for today. Everything else still works.")
        db.add(AiCall(visitor_id=visitor.id))
        db.commit()


# ---------- API ----------

@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.post("/api/session")
def start_session(request: Request, response: Response, db: Session = Depends(get_db)):
    """Called first by the page. Gives a new browser its own private id."""
    visitor_id = request.cookies.get(COOKIE)
    if not visitor_id or db.get(Visitor, visitor_id) is None:
        visitor_id = secrets.token_urlsafe(32)
        db.add(Visitor(id=visitor_id))
        db.commit()
    is_https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(COOKIE, visitor_id, max_age=60 * 60 * 24 * 90,
                        httponly=True, samesite="lax", secure=is_https)
    return {"ai_available": agent.has_api_key(), "max_file_mb": MAX_FILE_MB}


@app.get("/api/model")
def get_current_model(model: TrainedModel = Depends(get_model)):
    """Everything the dashboard, explorer and prediction form need."""
    return {
        "id": model.id,
        "filename": model.dataset.filename,
        "is_demo": model.dataset.visitor_id is None,
        "target_col": model.target_col,
        "metrics": model.metrics,
        "schema": model.schema,
        "profile": model.dataset.profile,
    }


def read_csv_upload(file: UploadFile) -> bytes:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported.")
    data = file.file.read(MAX_FILE_MB * 1024 * 1024 + 1)
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is too big. The limit is {MAX_FILE_MB} MB.")
    return data


@app.post("/api/upload")
def upload_dataset(file: UploadFile = File(...), target_col: str = Form(...), strategy: str = Form("fast"),
                   row_name: str = Form(""), visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    data = read_csv_upload(file)
    row_name = row_name.strip()[:30] or "rows"
    target_col = target_col.strip()
    if len(target_col) > 200:  # the database keeps up to 200 characters
        raise HTTPException(400, "The name of the column to predict is too long. The limit is 200 characters.")
    db.commit()  # don't hold a database connection open while training
    try:
        with training_lock:
            df = load_csv(data)
            result = train(df, target_col, "automl" if strategy == "automl" else "fast", row_name)
            profile = profile_data(df, target_col, row_name)
    except ValueError as error:
        # Nothing was saved, so the visitor keeps their previous model
        raise HTTPException(400, str(error))

    dataset = Dataset(visitor_id=visitor.id, filename=file.filename[-200:], csv_data=data, profile=profile)
    model = TrainedModel(target_col=target_col, metrics=result["metrics"], schema=result["schema"],
                         pipeline=to_bytes(result["pipeline"]))
    dataset.models.append(model)
    db.add(dataset)
    db.flush()  # gives the model its id
    visitor.current_model_id = model.id

    # Keep only the newest few datasets so the free database doesn't fill up
    old = db.scalars(select(Dataset).where(Dataset.visitor_id == visitor.id)
                     .order_by(Dataset.id.desc()).offset(MAX_DATASETS_PER_VISITOR)).all()
    for item in old:
        db.delete(item)
    db.commit()
    return {"status": "success", "model_id": model.id}


@app.post("/api/predict")
def predict(req: PredictRequest, model: TrainedModel = Depends(get_model),
            visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    try:
        result = predict_one(load_pipeline(model.id), model.schema, req.inputs)
    except ValueError as error:
        raise HTTPException(400, str(error))
    known = {c["name"] for c in model.schema}
    inputs = {k: str(v)[:200] for k, v in req.inputs.items() if k in known and v not in (None, "")}
    db.add(Prediction(visitor_id=visitor.id, model_id=model.id, inputs=inputs,
                      result=result["prediction"][:200], confidence=result["confidence"]))
    db.commit()
    return {**result, "target_col": model.target_col, "focus_class": model.metrics["focus_class"]}


@app.post("/api/predict-list")
def check_list(file: UploadFile = File(...), model: TrainedModel = Depends(get_model),
               visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    """Predict every row of a CSV. Returns the top rows to show and the full result to download."""
    data = read_csv_upload(file)
    focus = model.metrics["focus_class"]
    try:
        result, missing = predict_list(load_pipeline(model.id), model.schema, load_csv(data), focus)
    except ValueError as error:
        raise HTTPException(400, str(error))
    counts = {str(k): int(v) for k, v in result["Nexus answer"].value_counts().items()}
    db.add(ListCheck(visitor_id=visitor.id, model_id=model.id, filename=file.filename[-200:], counts=counts))
    db.commit()

    # On screen: a column that identifies the row (if there is one) and the three most important columns
    inputs = [c["name"] for c in model.schema]
    others = [c for c in result.columns[2:] if c not in inputs and c != model.target_col]
    shown = ["Nexus answer", "Nexus score", *others[:1], *[c for c in inputs if c in result.columns][:3]]
    preview = result[shown].head(50).astype(object)
    return {"counts": counts, "focus_class": focus, "target_col": model.target_col, "missing": missing,
            "columns": shown, "rows": preview.where(preview.notna(), "").values.tolist(),
            "csv": result.to_csv(index=False)}


@app.post("/api/chart")
def make_chart(req: ChartRequest, model: TrainedModel = Depends(get_model)):
    df = load_csv(model.dataset.csv_data)
    if req.var1 not in df.columns or req.var2 not in df.columns:
        raise HTTPException(400, "That column does not exist.")
    if req.var1 == req.var2:
        raise HTTPException(400, "Choose two different columns.")
    try:
        return chart_for_two_columns(df, req.var1, req.var2)
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.post("/api/explain")
def explain_chart(req: ChartRequest, model: TrainedModel = Depends(get_model),
                  visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    chart = make_chart(req, model)
    use_ai_call(db, visitor)
    try:
        return {"text": agent.ask_about_chart(chart, model.target_col)}
    except Exception as error:
        print("AI error:", error)
        raise HTTPException(502, "The AI service did not answer. Please try again.")


@app.post("/api/chat")
def chat(req: ChatRequest, model: TrainedModel = Depends(get_model),
         visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    use_ai_call(db, visitor)
    try:
        reply = agent.chat(req.message, req.history, load_csv(model.dataset.csv_data), model, load_pipeline(model.id))
        return {"reply": str(reply)}
    except Exception as error:
        print("AI error:", error)
        raise HTTPException(502, "The AI service did not answer. Please try again.")


@app.get("/api/history")
def history(current: TrainedModel = Depends(get_model), visitor: Visitor = Depends(get_visitor),
            db: Session = Depends(get_db)):
    models = db.scalars(select(TrainedModel).join(Dataset)
                        .where((Dataset.visitor_id == visitor.id) | Dataset.visitor_id.is_(None))
                        .order_by(TrainedModel.id.desc())).all()
    predictions = db.execute(select(Prediction, TrainedModel.target_col).join(TrainedModel)
                             .where(Prediction.visitor_id == visitor.id)
                             .order_by(Prediction.id.desc()).limit(20)).all()
    lists = db.execute(select(ListCheck, TrainedModel.target_col).join(TrainedModel)
                       .where(ListCheck.visitor_id == visitor.id).order_by(ListCheck.id.desc()).limit(20)).all()
    return {
        "lists": [{"filename": c.filename, "target_col": target, "counts": c.counts} for c, target in lists],
        "models": [{"id": m.id, "filename": m.dataset.filename, "target_col": m.target_col,
                    "model": m.metrics["best_model_name"], "f1": m.metrics["f1"],
                    "current": m.id == current.id} for m in models],
        "predictions": [{"target_col": target, "result": p.result, "confidence": p.confidence, "inputs": p.inputs}
                        for p, target in predictions],
    }


@app.post("/api/models/{model_id}/use")
def use_model(model_id: int, visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    if get_own_model(db, visitor, model_id) is None:
        raise HTTPException(404, "Model not found.")
    visitor.current_model_id = model_id
    db.commit()
    return {"status": "success"}


@app.delete("/api/my-data")
def delete_my_data(visitor: Visitor = Depends(get_visitor), db: Session = Depends(get_db)):
    """Deletes this visitor's uploads, models and predictions."""
    visitor.current_model_id = None
    db.execute(delete(Prediction).where(Prediction.visitor_id == visitor.id))
    db.execute(delete(ListCheck).where(ListCheck.visitor_id == visitor.id))
    db.execute(delete(Dataset).where(Dataset.visitor_id == visitor.id))
    db.commit()
    return {"status": "success"}


@app.get("/api/export_model")
def export_model(model: TrainedModel = Depends(get_model)):
    return Response(model.pipeline, media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="nexus_model.pkl"'})


app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8501")))
