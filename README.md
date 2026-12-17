# Nexus

Upload a CSV, choose the column you want to predict, and get a tested model without writing code.

Nexus predicts **categories** (such as Yes/No or pass/fail), not amounts.

## What it does

- **Overview:** how far to trust the model, what goes together with the answer, and how it did on rows it had never seen.
- **Predict:** check a whole list and get it back sorted, or check one case and see the reasons.
- **Compare:** a chart of any two columns, with an optional explanation from AI.
- **Your data:** missing values, a summary of each column, and a correlation heatmap.
- **Ask AI:** ask questions about the data (needs a Google Gemini key).
- **History:** go back to earlier models and predictions, or delete all your data.

Every score is written as a plain sentence, with its technical name next to it. "7 in 10 of the customers with Churn: Yes are found" is recall.

Each visitor gets a private space. New visitors start with a demo model that predicts which telecom customers will leave, trained on the IBM Telco customer churn sample dataset.

## Built with

Python, FastAPI, scikit-learn, Pandas, PostgreSQL (through SQLAlchemy), LangChain with Google Gemini, JavaScript and Chart.js.

## Run it on your computer

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/nanditabarai9239/Nexus.git
cd Nexus
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

Open http://localhost:8501. The first start takes a few extra seconds to train the demo model.

No other setup is needed: without a database address, Nexus uses a local SQLite file. To use Postgres or the AI features, copy `.env.example` to `.env` and fill it in.

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## How it works

1. **Reading the file** (`src/data_tools.py`): blank cells become missing values, and numbers stored as text become numbers. Columns that can't help, such as IDs, are left out, and the "Your data" page says why.
2. **Training** (`src/train_model.py`): 20% of the rows are put aside as a test. In Thorough mode, three models are compared on the other 80% with cross-validation (Quick mode trains one). The test rows are used only once, for the final scores.
3. **Predicting:** filling, scaling and encoding are saved together with the model in one scikit-learn pipeline, so a new input is treated exactly like the training data.
4. **Giving reasons:** for one prediction, each input is swapped for 20 values taken from other rows. If the score drops on average, the original value was pushing towards that answer. This shows what the model used, not what causes the result.
5. **Storing** (`src/database.py`): datasets, models and predictions are saved in the database. For a checked list, only the file name and totals are saved. A random ID in a cookie links each browser to its own data.

### Why not just pick the most accurate model?

In the demo data, 73% of customers stay. A model that always answers "stays" would be 73% accurate and find nobody who leaves. Nexus chooses by F1 on the rarer class instead, and gives mistakes on that class more weight.

| Demo model on the test rows | Accuracy | Leavers found | Right when it says "leaves" |
|---|---|---|---|
| Chosen by accuracy (first version) | 82% | 58% | 69% |
| Chosen by F1 (now) | 77% | 73% | 55% |

(The two versions split the test rows slightly differently.) It finds more leavers, but raises more false alarms. That makes sense when losing a customer costs more than an unnecessary call.

## Put it online for free

1. Create a project on [Neon](https://neon.com) and copy its Postgres connection string.
2. On [Render](https://render.com), choose **New > Blueprint** and select this repository. The settings come from `render.yaml`.
3. Paste the connection string as `DATABASE_URL`. `GOOGLE_API_KEY` can stay empty.

To see how many people have used the site, put the same `DATABASE_URL` in your local `.env` and run `python -m src.usage`.

## Limits

- Files up to 3 MB, 20,000 rows and 100 columns
- 5 datasets per visitor; the oldest is removed first
- 15 AI requests per visitor per day, and 200 for the whole site
- There are no accounts, so clearing cookies means losing access to your data
