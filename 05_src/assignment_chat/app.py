from assignment_chat.main import get_assignment_chat_agent
from langchain_core.messages import HumanMessage, AIMessage
import gradio as gr
from dotenv import load_dotenv
import os

from utils.logger import get_logger

_logs = get_logger(__name__)

llm = get_assignment_chat_agent()

load_dotenv('.secrets')

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.pop("LANGSMITH_API_KEY", None)


if not os.environ.get("OPENAI_API_KEY"):
    raise ValueError("Missing OPENAI_API_KEY environment variable")

def assignment_chat(message: str, history: list[dict]) -> str:
    langchain_messages = []
    n = 0
    _logs.debug(f"History: {history}")
    for msg in history:
        if msg['role'] == 'user':
            langchain_messages.append(HumanMessage(content=msg['content']))
        elif msg['role'] == 'assistant':
            langchain_messages.append(AIMessage(content=msg['content']))
            n += 1
            
    langchain_messages.append(HumanMessage(content=message))

    state = {
        "messages": langchain_messages,
        "llm_calls": n
    }

    response = llm.invoke(state)
    return response['messages'][len(response['messages']) - 1].content

initial_message = """
Hi, I’m Astra – your AI assistant for space launches and space exploration. 

I can help you with:
• Upcoming space events: launches, dockings, briefings, flybys.
• Background info on missions, rockets, agencies.
• Recent news and web updates about space.

Try asking things like:
• “Show me upcoming space launches in the next 14 days.”          
• “What is Falcon 9 and what is it used for?”                      
• “Use web search to find the latest news about the Artemis program.”  

You can also try:
• “List any docking or flyby events in the next 10 days.”
• “Explain the difference between Falcon 9 and Falcon Heavy.”
"""


chat = gr.ChatInterface(
    fn=assignment_chat,
    type="messages",
    chatbot=gr.Chatbot(placeholder= initial_message, type='messages')
)

if __name__ == "__main__":
    _logs.info('Starting Course Chat App...')
    chat.launch()
