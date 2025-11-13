import datetime as dt
import json
import operator
import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Literal

import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from typing_extensions import TypedDict, Annotated

from assignment_chat.prompts import return_instructions_root

# Load environment variables (including TAVILY_API_KEY, etc.)
load_dotenv(".env")
load_dotenv(".secrets")

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_space")

embedding_fn = OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)


chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
space_collection = chroma_client.get_or_create_collection(
    name="space_knowledge",
    embedding_function=embedding_fn,
)



@tool(
    "get_upcoming_space_events",
    description="Makes an API call to Launch Library 2.3.0 to retrieve upcoming space events.",
)
def request_space_events(
    n: int = 5,
    days: int = 14,
    search: str | None = None,
    type_ids: str | None = None,
):
    """
    Returns up to `n` upcoming space events within the next `days` days.
    Optional filters:
      - search: free-text search term
      - type_ids: comma-separated list of event type IDs
    """
    base = "https://ll.thespacedevs.com/2.3.0/events/upcoming/"
    today = dt.date.today().isoformat()
    until = (dt.date.today() + dt.timedelta(days=days)).isoformat()

    params = {
        "limit": max(1, min(n, 100)),
        "mode": "list",
        "ordering": "date",
        "date__gte": today,
        "date__lte": until,
    }
    if search:
        params["search"] = search
    if type_ids:
        params["type__ids"] = type_ids

    r = requests.get(base, params=params, timeout=15)
    r.raise_for_status()
    data = json.loads(r.text)
    results = data.get("results", [])

    if not results:
        return "No upcoming events found."

    lines = [
        f"{i + 1}. {e.get('name')} — "
        f"{(e.get('type') or {}).get('name', 'Event')} — "
        f"{e.get('date')} — id: {e.get('id')}"
        for i, e in enumerate(results)
    ]
    return "\n".join(lines)


@tool(
    "space_docs_search",
    description=(
        "Answer questions about space missions, rockets, agencies, and historic events "
        "using a semantic search over a curated space knowledge base."
    ),
)
def space_docs_search(query: str, n_results: int = 4):
    """
    Perform a semantic search over a persistent ChromaDB collection containing
    space-related documents (missions, rockets, agencies, etc.).

    Args:
        query: Natural language question from the user.
        n_results: Number of relevant chunks to retrieve.

    Returns:
        A formatted string with the top matching passages (optionally including titles),
        which the LLM can then summarize or use to answer the question.
    """
    results = space_collection.query(
        query_texts=[query],
        n_results=n_results,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return (
            "No relevant entries found in the space knowledge base for this question. "
            "Try rephrasing or asking about a different mission, rocket, or topic."
        )

    lines = []
    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        title = None
        if isinstance(meta, dict):
            title = meta.get("title")
        if title:
            lines.append(f"{i}. {title}\n{doc}")
        else:
            lines.append(f"{i}. {doc}")

    return "\n\n".join(lines)

# Tavily web search tool (requires TAVILY_API_KEY in environment)
search_tool = TavilySearch(
    max_results=3,
    name="tavily_search",  # tool name used by the model
    description='tavily_search(query="the search query") - a web search engine.',
)


def get_model_with_tools():
    """Bind tools to the chat model."""
    llm_chat_model = init_chat_model(
        "openai:gpt-4o-mini",
        temperature=0.7,
    )

    tools = [request_space_events, space_docs_search, search_tool]
    model_with_tools = llm_chat_model.bind_tools(tools)
    return model_with_tools


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


def llm_call(state: dict):
    """LLM decides whether to call a tool or not."""
    model_with_tools = get_model_with_tools()
    return {
        "messages": [
            model_with_tools.invoke(
                [SystemMessage(content=return_instructions_root())]
                + state["messages"]
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def tool_node(state: dict):
    """Performs the tool call."""
    tools = [request_space_events, space_docs_search, search_tool]
    tools_by_name = {t.name: t for t in tools}

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(
            ToolMessage(content=observation, tool_call_id=tool_call["id"])
        )
    return {"messages": result}


def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """
    Decide if we should continue the loop or stop
    based on whether the LLM made a tool call.
    """
    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END


def get_assignment_chat_agent():
    """Returns the assignment chat agent."""
    agent_builder = StateGraph(MessagesState)

    # Add nodes
    agent_builder.add_node("llm_call", llm_call)
    agent_builder.add_node("tool_node", tool_node)

    # Add edges to connect nodes
    agent_builder.add_edge(START, "llm_call")
    agent_builder.add_conditional_edges(
        "llm_call",
        should_continue,
        ["tool_node", END],
    )
    agent_builder.add_edge("tool_node", "llm_call")

    # Compile the agent
    agent = agent_builder.compile()
    return agent
