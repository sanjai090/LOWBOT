import pymupdf
import chromadb
import numpy as np
import json
import os
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai
# Gemini Configuration
client = genai.Client(api_key="GEMINI_API_KEY")  # Replace with your Gemini API key
model = "gemini-3.5-flash-lite"

# ChromaDB Configuration
client_db = chromadb.PersistentClient(path="./chroma_db")

collection = client_db.get_or_create_collection(
    name="bot_documents"
)

# Vector Search

def vector_search(question, top_k=3):

    question_vector = embedding_model.encode(
        question,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[question_vector.tolist()],
        n_results=top_k
    )

    return results

# RAG Answer Generation

def rag_answer(question):

    results = vector_search(question)

    context = ""

    for i in range(len(results["documents"][0])):
        context += results["documents"][0][i] + "\n"

    prompt = f"""
    You are LawBot, an AI Legal Information Assistant.

    Answer the user's question using only the legal
    information provided in the context.

    Context:
    {context}

    User Question:
    {question}

    Instructions:
    1. Give a clear and simple explanation.
    2. Mention relevant legal sections if available.
    3. Do not invent legal information.
    4. If the context does not contain the answer,
       say sufficient information is not available.
    5. Mention that this is general legal information,
       not professional legal advice.
    """

    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    return response.text

# Legal Information

def legal_information(question):

    answer = rag_answer(question)

    return answer


# Document Summarization

def summarize_document(filename):

    content = ""

    for doc in documents:

        if doc["filename"] == filename:
            content = doc["content"]
            break

    if not content:
        return "Document not found!"

    prompt = f"""
    You are LawBot, an AI Legal Assistant.

    Summarize the following legal document in simple English.

    Include:
    1. Main purpose of the Act.
    2. Important legal provisions.
    3. Rights and responsibilities.
    4. Important sections.
    5. Penalties, if mentioned.

    Legal Document:
    {content}

    Do not invent legal information.
    """

    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    return response.text


# Government Law Search

def search_law(question):

    results = vector_search(question)

    answer = ""

    for i in range(len(results["documents"][0])):

        answer += f"""
        Result: {i+1}

        Legal Information:
        {results["documents"][0][i]}

        Source:
        {results["metadatas"][0][i]["Filename"]}

        --------------------------------
        """

    if not answer:
        return "No relevant legal documents found."

    return answer

# Legal Terminology Explanation

def explain_terminology(term):

    results = vector_search(term)

    context = ""

    for i in range(len(results["documents"][0])):
        context += results["documents"][0][i] + "\n"

    prompt = f"""
    You are LawBot, an AI Legal Assistant.

    Explain the following legal term using the provided context.

    Legal Term: {term}

    Context:
    {context}

    Instructions:
    1. Explain the term in simple English.
    2. Give a real-world example.
    3. Explain its legal importance.
    4. Do not invent legal definitions.
    5. If sufficient information is unavailable,
       clearly mention it.
    """

    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    return response.text

# Document Question Answering

def document_qa(filename, question):

    question_vector = embedding_model.encode(
        question,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[question_vector.tolist()],
        n_results=3,
        where={"Filename": filename}
    )

    if not results["documents"][0]:
        return "No relevant information found in this document."

    context = ""

    for i in range(len(results["documents"][0])):
        context += results["documents"][0][i] + "\n"

    prompt = f"""
    You are LawBot, an AI Legal Information Assistant.

    Answer the question using only the selected document.

    Document: {filename}

    Context:
    {context}

    Question:
    {question}

    Instructions:
    1. Give a simple and clear answer.
    2. Mention relevant legal sections if available.
    3. Do not invent legal information.
    4. If the answer is unavailable, mention it.
    5. This is general legal information, not professional legal advice.
    """

    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    return response.text

# Important Clause Identification

def identify_clauses(question):

    results = vector_search(question)

    context = ""

    for i in range(len(results["documents"][0])):
        context += results["documents"][0][i] + "\n"

    prompt = f"""
    You are LawBot, an AI Legal Information Assistant.

    Identify important legal clauses using the provided context.

    User Request:
    {question}

    Legal Context:
    {context}

    Instructions:

    1. Identify important legal clauses.
    2. Highlight consumer rights and responsibilities.
    3. Identify duties and liabilities.
    4. Mention penalties wherever available.
    5. Include relevant section numbers.
    6. Explain each clause in simple English.
    7. Do not invent legal information.
    8. If information is unavailable, mention it.

    This is general legal information, not professional legal advice.
    """

    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    return response.text


# Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# PDF Processing

pdf_folder = "data"

documents = []

pdf_files = ["1.pdf", "2.pdf", "3.pdf"]

for file in pdf_files:

    file_path = os.path.join(pdf_folder, file)

    if not os.path.exists(file_path):
        print(file, "not found!")
        continue

    pdf = pymupdf.open(file_path)

    text = ""

    for page in pdf:
        text += page.get_text()

    documents.append({
        "filename": file,
        "content": text
    })

    print(file, ":", len(text), "characters extracted")

print("Total PDFs:", len(documents))


# Text Chunking

chunks = []

chunk_size = 1000
overlap = 200

for doc in documents:

    content = doc["content"]

    for i in range(0, len(content), chunk_size - overlap):

        chunk = content[i:i + chunk_size]

        if chunk.strip():

            chunks.append({
                "filename": doc["filename"],
                "content": chunk
            })

print("Total Chunks:", len(chunks))

# Embedding Generation

texts = [chunk["content"] for chunk in chunks]

chunk_vectors = embedding_model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Embedding Shape:", chunk_vectors.shape)

# Store Embeddings in ChromaDB

collection.upsert(
    ids=[str(i) for i in range(len(chunks))],
    documents=texts,
    embeddings=chunk_vectors.tolist(),
    metadatas=[
        {"Filename": chunk["filename"]}
        for chunk in chunks
    ]
)

print("Total Stored Documents:", collection.count())


# Agentic AI - Intent Detection

def detect_intent(user_input):

    prompt = f"""
    You are the intent detection system for LawBot,
    an AI Legal Information Assistant.

    Your responsibility is to identify whether the
    user's request is related to law or legal information.

    Legal requests include:
    - Legal questions
    - Government laws and Acts
    - Legal document summarization
    - Legal terminology
    - Legal rights and responsibilities
    - Legal procedures
    - Legal clauses and penalties
    - Questions about uploaded legal PDFs

    Non-legal requests include:
    - General knowledge
    - Mathematics
    - Programming
    - Entertainment
    - Sports
    - Personal conversations
    - General science

    User Input:
    {user_input}

    Return valid JSON:

    {{
        "is_legal": true,
        "task": "task_name",
        "filename": null,
        "query": "user question"
    }}

    If the request is not legal:

    {{
        "is_legal": false,
        "task": null,
        "filename": null,
        "query": null
    }}

    Available tasks:
    summarize, legal_information, search_law,
    explain_terminology, document_qa, identify_clauses.
    """

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    return json.loads(response.text)

# Agentic AI - Function Router

def lawbot_agent(user_input):

    intent = detect_intent(user_input)

    task = intent["task"]
    query = intent["query"]
    filename = intent["filename"]

    if task == "summarize":

        if not filename:
            return "Please provide a PDF filename."

        answer = summarize_document(filename)

    elif task == "legal_information":

        answer = legal_information(query)

    elif task == "search_law":

        answer = search_law(query)

    elif task == "explain_terminology":

        answer = explain_terminology(query)

    elif task == "document_qa":

        if not filename:
            return "Please provide a PDF filename."

        answer = document_qa(filename, query)

    elif task == "identify_clauses":

        answer = identify_clauses(query)

    else:

        answer = "Sorry, I couldn't identify your request."

    return answer