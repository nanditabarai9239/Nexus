"""Creates the shared demo model that every new visitor sees first."""
from pathlib import Path

from sqlalchemy import select

from src.database import Base, Dataset, SessionLocal, TrainedModel, engine
from src.data_tools import load_csv, profile_data
from src.train_model import to_bytes, train

DEMO_FILE = Path(__file__).resolve().parent.parent / "data" / "customer_churn.csv"


def find_demo_model(db):
    return db.scalar(select(TrainedModel).join(Dataset).where(Dataset.visitor_id.is_(None))
                     .order_by(TrainedModel.id.desc()).limit(1))


def setup():
    """Create the tables, and train the demo model if there isn't one yet."""
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if find_demo_model(db):
            return
        print("Training the demo model (first run only)...")
        data = DEMO_FILE.read_bytes()
        df = load_csv(data)
        result = train(df, "Churn", "automl", "customers")
        dataset = Dataset(filename="Demo: customer churn", csv_data=data,
                          profile=profile_data(df, "Churn", "customers"))
        dataset.models.append(TrainedModel(target_col="Churn", metrics=result["metrics"],
                                           schema=result["schema"], pipeline=to_bytes(result["pipeline"])))
        db.add(dataset)
        db.commit()


if __name__ == "__main__":
    setup()
    print("Demo model is ready.")
