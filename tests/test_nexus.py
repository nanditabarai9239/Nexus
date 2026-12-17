"""Run with: python -m pytest

Uses a temporary SQLite file, or the Postgres address in TEST_DATABASE_URL if it is set.
"""
import io
import os
import tempfile
import time
from types import SimpleNamespace

os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["GOOGLE_API_KEY"] = ""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server
from src.data_tools import load_csv


@pytest.fixture(scope="module")
def app():
    with TestClient(server.app):
        yield server.app


@pytest.fixture
def visitor(app):
    return new_visitor(app)


def new_visitor(app):
    client = TestClient(app)
    assert client.post("/api/session").status_code == 200
    return client


def flowers(rows=150):
    rng = np.random.default_rng(0)
    kind = np.repeat(["rose", "lily", "iris"], rows // 3)
    size = {"rose": 2.0, "lily": 6.0, "iris": 10.0}
    return pd.DataFrame({"petal": [size[k] + rng.normal(0, 0.3) for k in kind],
                         "color": rng.choice(["red", "blue"], len(kind)), "kind": kind})


def upload(client, table, target, strategy="fast", name="data.csv"):
    data = table if isinstance(table, bytes) else table.to_csv(index=False).encode()
    return client.post("/api/upload", files={"file": (name, data)}, data={"target_col": target, "strategy": strategy})


def predict(client, **inputs):
    return client.post("/api/predict", json={"inputs": inputs})


def test_new_visitor_sees_demo(visitor):
    model = visitor.get("/api/model").json()
    assert model["is_demo"] and model["target_col"] == "Churn"
    assert model["metrics"]["recall"] > 0.65
    assert model["metrics"]["accuracy"] > model["metrics"]["baseline_accuracy"]
    assert model["profile"]["missing_total"] == 11


def test_different_inputs_give_different_predictions(visitor):
    risky = predict(visitor, tenure=1, Contract="Month-to-month", InternetService="Fiber optic", MonthlyCharges=95).json()
    loyal = predict(visitor, tenure=70, Contract="Two year", InternetService="No", MonthlyCharges=20).json()
    assert risky["prediction"] == "Yes" and loyal["prediction"] == "No"


def check_list(client, table, name="list.csv"):
    return client.post("/api/predict-list", files={"file": (name, table.to_csv(index=False).encode())})


def test_prediction_gives_reasons(visitor):
    result = predict(visitor, tenure=1, Contract="Month-to-month", InternetService="Fiber optic").json()
    assert "Contract" in [r["column"] for r in result["reasons"]]


def test_patterns_match_the_data(visitor):
    patterns = visitor.get("/api/model").json()["metrics"]["patterns"]
    table = load_csv(open("data/customer_churn.csv", "rb").read())
    share = (table[table.Contract == "Month-to-month"].Churn == "Yes").mean()
    assert len(patterns) == 3
    assert any(f"{share:.0%}" in p and "Month-to-month" in p for p in patterns)


def test_list_is_sorted_and_complete(visitor):
    table = pd.read_csv("static/sample_customers.csv")
    result = check_list(visitor, table).json()
    full = pd.read_csv(io.StringIO(result["csv"]))
    assert sorted(full.customerID) == sorted(table.customerID)
    assert full["Nexus score"].is_monotonic_decreasing
    assert sum(result["counts"].values()) == 50 and result["columns"][2] == "customerID"
    # A row in the list gets the same score as when it is checked alone
    row = full.iloc[0]
    alone = predict(visitor, **{k: str(v) for k, v in row.items()}).json()
    assert alone["prediction"] == row["Nexus answer"] and abs(alone["confidence"] - row["Nexus score"]) < 0.001
    assert visitor.get("/api/history").json()["lists"][0]["counts"] == result["counts"]


def test_list_with_wrong_or_missing_columns(visitor):
    table = pd.read_csv("static/sample_customers.csv")
    assert check_list(visitor, flowers()).status_code == 400
    assert check_list(visitor, table.head(0)).status_code == 400
    assert check_list(visitor, table.drop(columns=["gender"])).json()["missing"] == ["gender"]
    upload(visitor, flowers(), "kind")
    assert check_list(visitor, flowers().drop(columns="kind")).json()["counts"] == {"rose": 50, "lily": 50, "iris": 50}


def test_new_upload_replaces_the_model(visitor):
    predict(visitor)  # the demo model is now in memory
    assert upload(visitor, flowers(), "kind", "automl").status_code == 200
    assert [predict(visitor, petal=p).json()["prediction"] for p in (2, 6, 10)] == ["rose", "lily", "iris"]


def test_visitors_cannot_see_each_others_data(app):
    a, b = new_visitor(app), new_visitor(app)
    model_id = upload(a, flowers(), "kind", name="private.csv").json()["model_id"]
    predict(a, petal=2)
    assert b.get("/api/model").json()["is_demo"]
    assert "private.csv" not in b.get("/api/history").text
    assert b.get("/api/history").json()["predictions"] == []
    assert b.post(f"/api/models/{model_id}/use").status_code == 404


def test_failed_upload_keeps_previous_model(visitor):
    upload(visitor, flowers(), "kind", name="good.csv")
    for table, target in [(flowers(), "nope"), (b"", "x"), (b"\x00\xff\x00junk", "x"), (flowers(30), "kind"),
                          (flowers(), "petal"), (flowers().assign(kind="rose"), "kind")]:
        response = upload(visitor, table, target)
        assert response.status_code == 400 and response.json()["detail"]
    assert visitor.get("/api/model").json()["filename"] == "good.csv"


def test_file_limits(visitor):
    assert upload(visitor, flowers(), "kind", name="data.xlsx").status_code == 400
    assert upload(visitor, b"a,b\n" + b"1,2\n" * 1_400_000, "b").status_code == 413


def test_messy_file(visitor):
    table = flowers()
    table["amount"] = table["petal"].map(lambda v: f" {v:.2f} ")
    table.loc[:9, "amount"] = "  "
    table["row_id"] = range(len(table))
    table["name"] = [f"person {i}" for i in range(len(table))]
    table["empty"] = None
    table["flag"] = table["petal"] > 5
    table.loc[0, "kind"] = None
    assert upload(visitor, table, "kind").status_code == 200
    model = visitor.get("/api/model").json()
    assert {c["name"] for c in model["schema"]} == {"petal", "color", "amount", "flag"}
    amount = next(c for c in model["profile"]["columns"] if c["name"] == "amount")
    assert amount["type"] == "number" and amount["missing"] == 10
    assert predict(visitor, petal="", color="never seen", flag="True").status_code == 200
    assert predict(visitor, petal="abc").status_code == 400


def test_old_datasets_are_removed_and_models_can_be_switched(visitor):
    for i in range(6):
        assert upload(visitor, flowers(), "kind", name=f"{i}.csv").status_code == 200
    models = visitor.get("/api/history").json()["models"]
    assert [m["filename"] for m in models] == ["5.csv", "4.csv", "3.csv", "2.csv", "1.csv", "Demo: customer churn"]
    assert visitor.post(f"/api/models/{models[-1]['id']}/use").status_code == 200
    assert visitor.get("/api/model").json()["is_demo"]


def test_delete_my_data(app):
    a, b = new_visitor(app), new_visitor(app)
    for client in (a, b):
        upload(client, flowers(), "kind")
        predict(client, petal=2)
    assert a.delete("/api/my-data").status_code == 200
    assert a.get("/api/history").json()["predictions"] == [] and a.get("/api/model").json()["is_demo"]
    assert len(b.get("/api/history").json()["predictions"]) == 1 and not b.get("/api/model").json()["is_demo"]


def test_charts(visitor):
    for var1, var2 in [("Contract", "Churn"), ("tenure", "MonthlyCharges"), ("Contract", "tenure"),
                       ("tenure", "Churn"), ("SeniorCitizen", "Churn")]:
        chart = visitor.post("/api/chart", json={"var1": var1, "var2": var2}).json()
        assert all(len(s["values"]) == len(chart["labels"]) > 1 for s in chart["series"])
    assert visitor.post("/api/chart", json={"var1": "tenure", "var2": "tenure"}).status_code == 400
    assert visitor.post("/api/chart", json={"var1": "nope", "var2": "tenure"}).status_code == 400


def test_needs_a_session(app):
    assert TestClient(app).get("/api/model").status_code == 401


def test_ai_limits(app, monkeypatch):
    client = new_visitor(app)
    ask = lambda: client.post("/api/chat", json={"message": "hi"}).status_code
    assert ask() == 503  # no key
    monkeypatch.setattr(server.agent, "has_api_key", lambda: True)
    monkeypatch.setattr(server.agent, "chat", lambda *args: "hello")
    monkeypatch.setattr(server, "AI_CALLS_PER_VISITOR", 2)
    assert [ask(), ask(), ask()] == [200, 200, 429]


def test_load_csv_counts_blank_cells():
    table = load_csv(b"a,b\n1, \n 2 ,x\n,y\n")
    assert table["a"].tolist()[:2] == [1, 2] and table.isna().sum().sum() == 2


def test_huge_header_is_refused_quickly(visitor):
    header = ",".join(["a"] * 1_400_000).encode()  # 2.8 MB: this froze the server for minutes before
    started = time.time()
    response = upload(visitor, header + b"\n", "c0")
    assert response.status_code == 400 and time.time() - started < 5


def test_number_classes_get_patterns(visitor):
    table = flowers().assign(kind=lambda t: t.kind.map({"rose": 1_000_000, "lily": 2_000_000, "iris": 3_000_000}))
    assert upload(visitor, table, "kind").status_code == 200
    model = visitor.get("/api/model").json()
    assert model["metrics"]["patterns"] and predict(visitor, petal=2).json()["prediction"] == "1000000"


def test_chart_ranges_start_at_the_real_minimum(visitor):
    chart = visitor.post("/api/chart", json={"var1": "tenure", "var2": "Churn"}).json()
    assert chart["labels"][0].startswith("0 to")


def test_column_empty_in_the_training_rows(visitor):
    table = flowers()
    table["kind"] = table["kind"].where(table.index >= 30)  # no answer in the first 30 rows
    table["late"] = np.where(table.index < 30, 1.0, np.nan)  # filled only where there is no answer
    assert upload(visitor, table, "kind").status_code == 200


def test_long_names(visitor):
    long_name = "n" * 250
    assert upload(visitor, flowers().rename(columns={"kind": long_name}), long_name).status_code == 400
    long_label = flowers().assign(kind=lambda t: t.kind.replace("rose", "r" * 250))
    assert upload(visitor, long_label, "kind").status_code == 200
    assert predict(visitor, petal=2).json()["prediction"] == "r" * 250


def test_gemini_answer_in_parts_is_joined():
    part = lambda text: SimpleNamespace(text=text)
    answer = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part("Month-to-month "),
                                                                                    part("churns most.")]))])
    assert server.agent.reply_text(answer) == "Month-to-month churns most."
    with pytest.raises(ValueError):
        server.agent.reply_text(SimpleNamespace(candidates=[]))


def test_agent_steps_are_read_with_or_without_the_json_fence():
    parse = server.agent.ActionParser().parse
    step = '{"action": "run_prediction", "action_input": "{\\"tenure\\": 2}"}'
    for reply in [f"```json\n{step}\n```", f"<div>\n  <action>\n    {step}\n  </action>\n</div>", f"岨:~{{!{step}!~}}"]:
        action = parse(reply)
        assert action.tool == "run_prediction" and action.tool_input == '{"tenure": 2}'
    assert parse('{"action": "Final Answer", "action_input": "Month-to-month"}').return_values["output"] == "Month-to-month"
    assert parse("Month-to-month churns most.").return_values["output"] == "Month-to-month churns most."


def test_wide_rows_are_refused_however_they_are_hidden(visitor):
    wide = ",".join(["a"] * 1_400_000)
    for data in [f"\n{wide}\n1\n", f"   \n{wide}\n1\n", f'"x\ny",{wide}\n1\n', f"x,y\n{wide}\n"]:
        started = time.time()
        assert upload(visitor, data.encode(), "x").status_code == 400 and time.time() - started < 5


def test_old_mac_line_endings():
    table = load_csv(b"x,y\r1,p\r2,q\r")
    assert table["x"].tolist() == [1, 2] and table["y"].tolist() == ["p", "q"]


def test_files_with_a_bom():
    assert list(load_csv("﻿x,y\n1,p\n".encode())) == ["x", "y"]
    wide = ",".join(["a"] * 1_400_000)
    for data in [f'﻿"x\n{wide}\n",y\n1,2\n', f"﻿{wide}\n1\n"]:
        started = time.time()
        with pytest.raises(ValueError):
            load_csv(data.encode())
        assert time.time() - started < 5
