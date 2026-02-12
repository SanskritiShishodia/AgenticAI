import streamlit as st
import os
import tempfile
from typing import Annotated, List, TypedDict
from dotenv import load_dotenv

# --- LANGCHAIN & AGENT IMPORTS ---
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools.google_scholar import GoogleScholarQueryRun
from langchain_community.utilities.google_scholar import GoogleScholarAPIWrapper
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_experimental.tools import PythonREPLTool
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# --- 1. STATE DEFINITION ---
class GraphState(TypedDict):
    # Annotated with add_messages so new messages are appended to the history
    messages: Annotated[List[BaseMessage], add_messages]

# --- 2. TOOL DEFINITIONS ---

# A. PDF Search Tool (Wrapped as a tool)
@tool
def search_uploaded_pdfs(query: str):
    """
    USE THIS TOOL FIRST if the user mentions 'files', 'documents', 'both files', 
    'my uploads', or asks what is inside the uploaded content. 
    Input should be a search query summarizing what the user wants to find.
    """
    if "retriever" not in st.session_state:
        return "Error: No PDFs have been uploaded. Tell the user to upload and index PDFs in the sidebar."
    
    docs = st.session_state.retriever.invoke(query)
    if not docs:
        return "The search returned no results from the uploaded PDFs."
        
    return "\n\n".join([d.page_content for d in docs])

# B. Other Tools
scholar_tool = GoogleScholarQueryRun(api_wrapper=GoogleScholarAPIWrapper(serp_api_key=os.getenv("SERP_API_KEY")))
arxiv_tool = ArxivQueryRun()
python_tool = PythonREPLTool()

# Combine all tools into a list
tools = [search_uploaded_pdfs, scholar_tool, arxiv_tool, python_tool]

# --- 3. LLM SETUP WITH TOOL BINDING ---
llm = ChatGroq(model="mixtral-8x7b-32768", temperature=0.1)
llm_with_tools = llm.bind_tools(tools)

# --- 4. AGENT NODES ---
    
def call_model(state: GraphState):
    system_prompt = SystemMessage(content=(
        "You are a professional Research Assistant with access to uploaded documents and web tools. "
        "1. If the user asks about 'the files', 'all files', or 'my documents', you MUST use the 'search_uploaded_pdfs' tool. "
        "2. If the user's request is broad (like 'what do the files say?'), use the tool with a query like 'summary of main topics' to get information. "
        "3. Do not ask for clarification if you can use a tool to find the answer yourself. "
        "4. Always summarize the findings from all files if multiple files were uploaded."
        "5. If you need academic papers, use 'google_scholar' or 'arxiv'. "
        "6. For math, use 'Python_REPL'. "
        "7. Only call ONE tool at a time. Provide clear, cited answers."
    ))
        
    # Prepend the system prompt to the conversation history
    messages = [system_prompt] + state["messages"]
    
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# --- 5. BUILD THE AGENTIC GRAPH ---
workflow = StateGraph(GraphState)

# Define the two nodes
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))

# Define the logic
workflow.add_edge(START, "agent")

# The tools_condition is the "Agentic" part:
# If the LLM calls a tool, go to the "tools" node.
# If the LLM just talks, go to END.
workflow.add_conditional_edges(
    "agent",
    tools_condition,
)

# After the tool runs, it goes back to the agent to summarize the findings
workflow.add_edge("tools", "agent")

app = workflow.compile()

# --- 6. STREAMLIT UI ---
st.set_page_config(page_title="Agentic Research Pro", layout="wide")
st.title("🕵️‍♂️ Agentic Research Assistant")
st.subheader("Powered by Tool Delegation")

with st.sidebar:
    st.header("📁 Document Upload")
    uploaded_files = st.file_uploader("Upload Research PDFs", accept_multiple_files=True, type=["pdf"])
    
    if st.button("Process & Index"):
        if uploaded_files:
            with st.spinner("Indexing PDFs..."):
                all_docs = []
                for file in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False) as tmp:
                        tmp.write(file.read())
                        loader = PyPDFLoader(tmp.name)
                        all_docs.extend(loader.load())
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                splits = text_splitter.split_documents(all_docs)
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                vectorstore = FAISS.from_documents(splits, embeddings)
                st.session_state.retriever = vectorstore.as_retriever()
                st.success("PDFs Ready!")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    st.chat_message(role).write(msg.content)

user_query = st.chat_input("Ask anything...")

if user_query:
    # Add user message to state
    new_message = HumanMessage(content=user_query)
    st.session_state.messages.append(new_message)
    st.chat_message("user").write(user_query)
    
    with st.status("Agent is delegating tasks...", expanded=True) as status:
        # Run the Agentic Graph
        inputs = {"messages": st.session_state.messages}
        result = app.invoke(inputs)
        
        # The last message in the graph is the final answer
        final_response = result["messages"][-1]
        status.update(label="Research Complete!", state="complete")
    
    st.session_state.messages.append(final_response)
    st.chat_message("assistant").write(final_response.content)