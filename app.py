import streamlit as st
from openai import OpenAI
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo.operations import SearchIndexModel
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from time import sleep
from dotenv import load_dotenv

load_dotenv()

st.title("MongoDB RAG Chatbot (Full LLM)")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPEN_ROUTER_API_KEY"),
)

embedding_model = "text-embedding-3-large"
chat_model = "openai/gpt-oss-120b:free"

def get_embeddings(text):
    response = client.embeddings.create(
        input=text,
        model=embedding_model
    )
    return response.data[0].embedding

def generate_answer(context, question):
    prompt = f"""
You are an AI assistant. Answer ONLY using the context below.

Context:
{context}

Question:
{question}

If the answer is not in the context, say "Not found in document".
"""

    response = client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

file_path = None

if uploaded_file:
    file_path = f"temp_{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success("File uploaded")

if not file_path:
    file_path = os.getenv("PDF_URL")

uri = os.getenv("MONGODB_URI")
mongo = MongoClient(uri, server_api=ServerApi('1'), tls=True)
collection = mongo["ragdb"]["semantic_search"]


if st.button("Process Document"):

    loader = PyPDFLoader(file_path)
    data = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=20
    )

    docs = splitter.split_documents(data)

    insert_docs = [{
        "text": doc.page_content,
        "embedding": get_embeddings(doc.page_content)
    } for doc in docs]

    collection.insert_many(insert_docs)

    index_name = "vector_index"

    search_model = SearchIndexModel(
        definition={
            "fields": [
                {
                    "type": "vector",
                    "numDimensions": 3072,
                    "path": "embedding",
                    "similarity": "cosine"
                }
            ]
        },
        name=index_name,
        type="vectorSearch"
    )

    try:
        collection.create_search_index(model=search_model)
    except:
        pass

    st.info("Building index...")

    while True:
        indices = list(collection.list_search_indexes(index_name))
        if len(indices) and indices[0].get("queryable"):
            break
        sleep(5)

    st.success("Ready for chat")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask something about the document"):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    query_embedding = get_embeddings(prompt)

    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "queryVector": query_embedding,
                "path": "embedding",
                "numCandidates": 3072,
                "limit": 5
            }
        },
        {
            "$project": {
                "_id": 0,
                "text": 1
            }
        }
    ]

    results = collection.aggregate(pipeline)

    context_chunks = [doc["text"] for doc in results]
    context = "\n\n".join(context_chunks)

    answer = generate_answer(context, prompt)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.markdown(answer)