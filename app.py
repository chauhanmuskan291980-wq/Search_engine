import os
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import Tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

# For newer/older LangChain compatibility
try:
    from langchain.agents import initialize_agent, AgentType
except ImportError:
    from langchain_classic.agents import initialize_agent, AgentType


# -------------------------------------------------
# Load Environment Variables
# -------------------------------------------------
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="AI Search Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Search Agent")
st.write("Ask questions using Wikipedia, DuckDuckGo, and arXiv search.")


# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.header("Settings")

    model_name = st.selectbox(
        "Choose Groq Model",
        [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
        ],
    )

    st.write("Make sure your `.env` file contains:")
    st.code("GROQ_API_KEY=your_groq_api_key")


# -------------------------------------------------
# Check API Key
# -------------------------------------------------
if not groq_api_key:
    st.error("GROQ_API_KEY not found. Please add it inside your .env file.")
    st.stop()


# -------------------------------------------------
# LLM
# -------------------------------------------------
llm = ChatGroq(
    model=model_name,
    groq_api_key=groq_api_key,
    temperature=0,
    streaming=True,
)


# -------------------------------------------------
# Custom arXiv Tool
# This avoids the broken arxiv Python package issue
# -------------------------------------------------
def search_arxiv(query: str) -> str:
    try:
        encoded_query = quote_plus(f"all:{query}")

        url = (
            "https://export.arxiv.org/api/query"
            f"?search_query={encoded_query}"
            "&start=0"
            "&max_results=3"
            "&sortBy=relevance"
            "&sortOrder=descending"
        )

        response = requests.get(url, timeout=20)
        response.raise_for_status()

        root = ET.fromstring(response.text)

        ns = {
            "atom": "http://www.w3.org/2005/Atom"
        }

        entries = root.findall("atom:entry", ns)

        if not entries:
            return "No arXiv papers found for this query."

        results = []

        for entry in entries:
            title = entry.find("atom:title", ns).text.strip()
            summary = entry.find("atom:summary", ns).text.strip()
            published = entry.find("atom:published", ns).text.strip()[:10]
            paper_url = entry.find("atom:id", ns).text.strip()

            authors = []
            for author in entry.findall("atom:author", ns):
                name = author.find("atom:name", ns)
                if name is not None:
                    authors.append(name.text.strip())

            clean_summary = " ".join(summary.split())

            results.append(
                f"Title: {title}\n"
                f"Published: {published}\n"
                f"Authors: {', '.join(authors)}\n"
                f"URL: {paper_url}\n"
                f"Summary: {clean_summary}\n"
            )

        return "\n\n".join(results)

    except Exception as e:
        return f"arXiv search error: {str(e)}"


arxiv_tool = Tool(
    name="Arxiv Search",
    func=search_arxiv,
    description="Useful for searching research papers, academic papers, machine learning papers, AI papers, and computer science papers from arXiv."
)


# -------------------------------------------------
# Wikipedia Tool
# -------------------------------------------------
wiki_api_wrapper = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=1500
)

wikipedia_tool = WikipediaQueryRun(
    api_wrapper=wiki_api_wrapper
)


# -------------------------------------------------
# DuckDuckGo Tool
# -------------------------------------------------
duckduckgo_tool = DuckDuckGoSearchRun()


# -------------------------------------------------
# Tools List
# -------------------------------------------------
tools = [
    wikipedia_tool,
    duckduckgo_tool,
    arxiv_tool,
]


# -------------------------------------------------
# Agent
# -------------------------------------------------
agent_executor = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True,
)


# -------------------------------------------------
# Chat UI
# -------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_query = st.chat_input("Ask something...")

if user_query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        callback_container = st.container()
        st_callback = StreamlitCallbackHandler(callback_container)

        try:
            response = agent_executor.invoke(
                {"input": user_query},
                callbacks=[st_callback],
            )

            answer = response["output"]

            st.write(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

        except Exception as e:
            error_message = f"Error: {str(e)}"
            st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                }
            )