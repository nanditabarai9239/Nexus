"""The AI assistant (Google Gemini through LangChain)."""
import json
import os
import time

from google.api_core import exceptions as google_errors
from langchain.agents import AgentType, initialize_agent
from langchain.agents.structured_chat.output_parser import StructuredChatOutputParser
from langchain.tools import tool
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import _parse_chat_history

from src.data_tools import is_text
from src.train_model import predict_one

# The lite model answers in a few seconds; gemini-3.5-flash can take half a minute per answer
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TIMEOUT_SECONDS = 40
BUSY_ERRORS = (google_errors.ServiceUnavailable, google_errors.ResourceExhausted, google_errors.DeadlineExceeded)


def has_api_key():
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    return bool(key) and key != "your_gemini_api_key_here"


def reply_text(response) -> str:
    """The whole answer as one text. Newer Gemini models can split one answer into several parts."""
    parts = response.candidates[0].content.parts if response.candidates else []
    text = "".join(getattr(part, "text", "") for part in parts).strip()
    if not text:
        raise ValueError("Gemini returned an empty answer.")
    return text


class Gemini(ChatGoogleGenerativeAI):
    """Gemini with a time limit, one retry when Google is busy, and the whole answer as one text.

    The pinned langchain-google-genai retries every error up to 10 times with no time limit,
    and LangChain reads only the first part of an answer that comes in several parts.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        contents = _parse_chat_history(messages, self.convert_system_message_to_human)
        params = self._prepare_params(stop, **kwargs)
        for attempt in (1, 2):
            try:
                response = self.client.generate_content(contents, **params,
                                                        request_options={"timeout": TIMEOUT_SECONDS})
                break
            except BUSY_ERRORS:
                if attempt == 2:
                    raise
                time.sleep(2)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply_text(response)))])


def get_llm():
    return Gemini(model=MODEL_NAME, temperature=0.2, convert_system_message_to_human=True)


class ActionParser(StructuredChatOutputParser):
    """Reads the agent's next step even when Gemini leaves out the ```json fence around it.

    Without the fence LangChain treats the whole reply as the final answer, so the visitor
    would see the raw tool call instead of its result.
    """

    def parse(self, text: str):
        if "```" in text:
            return super().parse(text)
        decoder = json.JSONDecoder()
        for start in (i for i, char in enumerate(text) if char == "{"):
            try:
                step, _ = decoder.raw_decode(text, start)
            except ValueError:
                continue
            if isinstance(step, dict) and "action" in step:
                if step["action"] == "Final Answer":
                    return AgentFinish({"output": str(step.get("action_input", ""))}, text)
                return AgentAction(step["action"], step.get("action_input", {}), text)
        return AgentFinish({"output": text}, text)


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
        agent_kwargs={"output_parser": ActionParser()},
        handle_parsing_errors=True,
        max_iterations=5,
        max_execution_time=90,  # seconds, so a visitor never waits for minutes
    )
    earlier = "\n".join(f"{m.role}: {m.content}" for m in history[-5:])
    answer = agent.invoke({"input": f"Earlier messages:\n{earlier}\n\nQuestion: {message}"})["output"]
    if answer.startswith("Agent stopped"):
        return "I could not finish that answer in time. Please try a shorter or simpler question."
    return answer.replace("**", "")  # the page shows plain text, so drop Markdown bold
