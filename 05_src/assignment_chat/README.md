# **Agent for Assisting with Space Events and Space Exploration Updates**

Authors:
- Sneha Gupta

This agent was envisioned as an assistant to help with common tasks related to **space launches, missions, and exploration**. For now, the system is capable of retrieving upcoming space events from an external API, answering background questions using a semantic knowledge base, and fetching recent space-related information from the web, all returned as natural language responses.

The agent is comprised by:

- **An API that requests data about upcoming space events (Service 1).**
  - Calls are requested from the [Launch Library 2.3.0 Events API](https://ll.thespacedevs.com/2.3.0/events/upcoming/).
  - Implemented as the tool `get_upcoming_space_events`, which:
    - Accepts parameters such as `n` (number of events), `days` (look-ahead window), and optional `search` / `type_ids`.
    - Returns a concise, human-readable list of events (name, type, date/time, and ID) instead of raw JSON.

- **A semantic query using a ChromaDB instance with file persistence (Service 2).**
  - Implemented as the tool `space_docs_search`.
  - Uses a persistent ChromaDB collection called `space_knowledge`, stored in the `chroma_space` directory.
  - The dataset was created as a small curated list of space topics defined directly in Python for this proof of concept, including:
    - Falcon 9  
    - Falcon Heavy  
    - Artemis Program  
    - James Webb Space Telescope (JWST)  
    - International Space Station (ISS)  
  - Each entry has a `title` and a descriptive paragraph about the mission/vehicle/program.
  - The embeddings use the `text-embedding-3-small` model as used in class. The process consisted of the following steps (implemented in `build_space_knowledge.py`):
    - (a) Defining a Python list of `(title, description)` pairs representing the curated space topics.  
    - (b) Creating a **persistent** ChromaDB client pointing to a local directory (`chroma_space`).  
    - (c) Configuring an `OpenAIEmbeddingFunction` with the `text-embedding-3-small` model and `OPENAI_API_KEY`.  
    - (d) Creating (or recreating) a ChromaDB collection named `space_knowledge` and calling:
      ```python
      collection.add(documents=documents, metadatas=metadatas, ids=ids)
      ```
      to store documents, metadata (titles), and their embeddings.
    - (e) At query time, embedding the user’s question with the same embedding function and using:
      ```python
      space_collection.query(query_texts=[query], n_results=...)
      ```
      to obtain the closest matches from the collection and return the relevant passages as context for the final answer.

- **A web search tool for fresh space-related information (Service 3).**
  - Implemented using `TavilySearch` as the tool `tavily_search`.
  - Used to fetch recent or web-only information, such as:
    - Latest news about a mission
    - New launch announcements
    - Recent scientific results from telescopes or probes
  - The results are summarized and integrated into Astra’s natural language responses.

- **A user interface implemented using Gradio.**
  - The Gradio UI is defined in `app.py` and wraps a LangGraph-based agent built in `main.py`.
  - The agent:
    - Uses a custom system prompt (`prompts.py`) to define Astra’s role, tone, and tool usage rules.
    - Decides when to answer directly vs. call one of the three tools.
  - The interface allows the user to interact with Astra in a conversational way, sending chat messages and seeing responses in the browser.

- A series of sample prompts can be used to exercise each service, for example:
  - “Show me upcoming space launches in the next 14 days.”  
  - “What is Falcon 9 and what is it used for?”  
  - “Explain the difference between Falcon 9 and Falcon Heavy.”  
  - “Use web search to find the latest news about the Artemis program.”


## **How to use**
```bash
python 05_src/assignment_chat/app.py

