import streamlit as st
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import os
from dotenv import load_dotenv

os.environ["HF_TOKEN"] = "add_your_huggingface_token_here"
print("HF_TOKEN set. {os.environ}")

# ----------------------------------
# Streamlit Page Config
# ----------------------------------
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 RAG Chatbot")
st.caption("Powered by Chroma + LangChain + Groq")

# ----------------------------------
# Sidebar (API Key)
# ----------------------------------
with st.sidebar:
    st.header("Settings")
    groq_api_key = st.text_input("Groq API Key", type="password")
    show_chunks = st.checkbox("Show retrieved chunks", value=False)

# ----------------------------------
# Stop if API key missing
# ----------------------------------
if not groq_api_key:
    st.warning("Please enter your Groq API key to continue.")
    st.stop()

# ----------------------------------
# Load Vector Store ONCE
# ----------------------------------
if "rag_chain" not in st.session_state:
    with st.spinner("Loading knowledge base..."):

        # ⚠️ Must match embedding used during indexing
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )

        vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings,
        )
        print("Vector store loaded.")

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3},
        )
        st.session_state.retriever = retriever

        llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="openai/gpt-oss-120b",
            temperature=0,
        )

        prompt = PromptTemplate.from_template(
            """You are FUTO AI, an assistant that understands FUTO student culture.
            Use the retrieved context to answer the question. , you can make meaninful infernce based on the available data. 
            always be concised and try to speak in the students tone as much as possible

Context:
{context}

Question:
{question}
"""
        )

        st.session_state.rag_chain = (
            {
                "context": retriever,
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

# ----------------------------------
# Chat History
# ----------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi 👋 I’m a RAG chatbot. Ask me questions based on my knowledge base.",
        }
    ]

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ----------------------------------
# Chat Input
# ----------------------------------
if user_input := st.chat_input("Ask a question..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # ----------------------------------
    # Retrieve documents (for display)
    # ----------------------------------
    retrieved_docs = st.session_state.retriever.invoke(user_input)

    # ----------------------------------
    # Assistant response
    # ----------------------------------
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = st.session_state.rag_chain.invoke(user_input)
            st.write(answer)

            # ----------------------------------
            # Show retrieved chunks (optional)
            # ----------------------------------
            if show_chunks:
                with st.expander("📄 Retrieved Context Chunks"):
                    for i, doc in enumerate(retrieved_docs, 1):
                        st.markdown(f"**Chunk {i}**")
                        st.write(doc.page_content)
                        if doc.metadata:
                            st.caption(f"Metadata: {doc.metadata}")
                        st.divider()

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})
