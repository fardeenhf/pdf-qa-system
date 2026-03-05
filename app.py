import streamlit as st
from streamlit_chat import message
import os
from operator import itemgetter

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_qdrant import QdrantVectorStore

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableMap

from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline


st.set_page_config(page_title="PDF QA System")
st.title("PDF QA System")


if st.sidebar.button("Reset Chat"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]


if "conversation" not in st.session_state:
    st.session_state.conversation = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processComplete" not in st.session_state:
    st.session_state.processComplete = False


uploaded_file = st.sidebar.file_uploader("Upload a PDF file", type="pdf")


def handle_userinput(user_question):

    with st.spinner("Generating response..."):

        result = st.session_state.conversation.invoke({"question": user_question})

        response = str(result)
        st.session_state.chat_history.append(f"You: {user_question}")
        st.session_state.chat_history.append(f"Bot: {response}")

    response_container = st.container()

    with response_container:
        for i, messages in enumerate(st.session_state.chat_history):

            if i % 2 == 0:
                message(messages, is_user=True, key=str(i))
            else:
                message(messages, key=str(i))


def process_pdf(pdf_file):

    loader = PyPDFLoader(pdf_file)
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=150
    )

    doc_list = []

    for page in pages:

        splits = text_splitter.split_text(page.page_content)

        for split in splits:

            doc_string = Document(
                page_content=split,
                metadata={"source": "Uploaded PDF"}
            )

            doc_list.append(doc_string)

    return doc_list


embed_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


def get_qa_chain(vectorstore, num_chunks):

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": num_chunks}
    )

    prompt_str = """
You are a helpful assistant.

Use the context below to answer the question clearly and briefly.

Context:
{context}

Question:
{question}

Answer:
"""
    prompt = ChatPromptTemplate.from_template(prompt_str)


    pipe = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_new_tokens=256
)
    llm = HuggingFacePipeline(pipeline=pipe)


    query_fetcher = itemgetter("question")

    retrieval_pipeline = query_fetcher | retriever

    setup_pipeline = RunnableMap({
        "question": query_fetcher,
        "context": retrieval_pipeline
    })

    qa_chain = setup_pipeline | prompt | llm

    return qa_chain


if uploaded_file:

    with open("uploaded_temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    doc_list = process_pdf("uploaded_temp.pdf")

    vectorstore = QdrantVectorStore.from_documents(
        doc_list,
        embed_model,
        url=st.secrets["QDRANT_URL"],
        api_key=st.secrets["QDRANT_API_KEY"],
        collection_name="pdf_doc",
        force_recreate=True
    )

    st.session_state.processComplete = True


if st.session_state.processComplete:

    num_chunks = 3

    st.session_state.conversation = get_qa_chain(vectorstore, num_chunks)

    user_question = st.chat_input("Ask a question about the PDF")

    if user_question:
        handle_userinput(user_question)