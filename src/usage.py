"""Prints how many people have really used the site: python -m src.usage

A visitor is one browser, so one person on a phone and a laptop counts twice.
"""
from sqlalchemy import func, select, union

from src.database import Dataset, ListCheck, Prediction, SessionLocal, Visitor

with SessionLocal() as db:
    opened = db.scalar(select(func.count()).select_from(Visitor))
    active = union(select(Prediction.visitor_id), select(ListCheck.visitor_id),
                   select(Dataset.visitor_id).where(Dataset.visitor_id.is_not(None))).subquery()
    used = db.scalar(select(func.count()).select_from(active))
    uploads = db.scalar(select(func.count()).select_from(Dataset).where(Dataset.visitor_id.is_not(None)))
    predictions = db.scalar(select(func.count()).select_from(Prediction))
    lists = db.scalar(select(func.count()).select_from(ListCheck))
print(f"Browsers that opened the site:          {opened}")
print(f"Browsers that uploaded or predicted:    {used}")
print(f"Datasets stored: {uploads}   Predictions: {predictions}   Lists checked: {lists}")
