"""The AI assistant (Google Gemini through LangChain)."""
import json
import os

from langchain.agents import AgentType, initialize_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from src.data_tools import is_text
from src.train_model import predict_one

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


def has_api_key():
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    return bool(key) and key != "your_gemini_api_key_here"


def get_llm():
    return ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.2, convert_system_message_to_human=True)


def ask_about_chart(chart: dict, target: str) -> str:
    prompt = f"""You are a data analyst. The goal of this dataset is to predict '{target}'.
Explain in 1 or 2 short paragraphs what this chart shows and why it might matter.
Use the real numbers. Do not claim that one thing causes another. Plain text only.

Chart: {json.dumps(chart)}"""
    return get_llm().invoke(prompt).content


def build_tools(df, trained_model, pipeline):
    """The tools are created per request, so they only ever see this visitor's data."""

    @tool
    def get_dataset_summary(query: str = "") -> str:
        """Returns the columns, basic statistics and the model's test scores. Use this first."""
        scores = {k: trained_model.metrics[k] for k in ("best_model_name", "accuracy", "precision", "recall", "f1")}
        return (f"{len(df)} rows. The model predicts '{trained_model.target_col}'. Test scores: {scores}\n"
                f"Patterns: {' '.join(trained_model.metrics['patterns'])}\n"
                f"{df.describe(include='all').to_string()}")

    @tool
    def average_by_group(group_column: str, number_column: str) -> str:
        """Average of a number column for each value of a group column."""
        if group_column not in df.columns or number_column not in df.columns:
            return f"Unknown column. Available: {', '.join(df.columns)}"
        if is_text(df[number_column]):
            return f"'{number_column}' is not a number column."
        return df.groupby(group_column)[number_column].mean().head(50).to_string()

    @tool
    def run_prediction(values_json: str) -> str:
        """Predicts the target. Input: a JSON object of column names and values. Missing columns are allowed."""
        try:
            result = predict_one(pipeline, trained_model.schema, json.loads(values_json))
            return f"{trained_model.target_col}: {result['prediction']} (model score {result['confidence']:.0%})"
        except Exception as error:
            return f"Could not predict: {error}"

    return [get_dataset_summary, average_by_group, run_prediction]


def chat(message: str, history: list, df, trained_model, pipeline) -> str:
    agent = initialize_agent(
        build_tools(df, trained_model, pipeline),
        get_llm(),
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True,
        max_iterations=5,
    )
    earlier = "\n".join(f"{m.role}: {m.content}" for m in history[-5:])
    return agent.invoke({"input": f"Earlier messages:\n{earlier}\n\nQuestion: {message}"})["output"]
