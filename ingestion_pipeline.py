
import os
import requests
from huggingface_hub import InferenceClient

def load_documents(docs_dir: str) -> list[dict]:

    
    documents = []

    for filename in os.listdir(docs_dir):
        file_path = os.path.join(docs_dir, filename)


        if os.path.isfile(file_path):


            with open(file_path, "r", encoding="utf-8") as file:

                content = file.read()

            documents.append({
                "source": filename,
                "text": content
            })

    return documents

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]

        if chunk:  
            chunks.append(chunk)

        
        if i + chunk_size >= len(text):
            break

    return chunks








model_name = "sentence-transformers/all-MiniLM-L6-v2"

def get_embedding(text: str) -> list[float]:
    client = InferenceClient(
        provider="hf-inference",
        api_key=os.getenv("HF_API_KEY")
    )
    result = client.feature_extraction(text, model=model_name)
    return result.tolist()  
# if __name__ == "__main__":
#     from dotenv import load_dotenv
#     load_dotenv()

#     vector = get_embedding("Acrux Core is an LLM-ops platform.")
#     print(type(vector))
#     print(len(vector))
#     print(vector[:5]) 

import chromadb

def build_collection(chroma_path: str, collection_name: str):
    
    
    client = chromadb.PersistentClient(path=chroma_path)

    
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  
    )

    return collection


def ingest():
    docs = load_documents("data/docs")
    collection = build_collection("chroma_store", "acrux_docs")

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    
    for doc in docs:
        chunks = chunk_text(doc["text"])

        for chunk_index, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)

            ids.append(f"{doc['source']}_{chunk_index}")
            embeddings.append(embedding)
            documents.append(chunk)
            metadatas.append({
                "source": doc["source"],
                "chunk": chunk_index
            })

    
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print(f"successfully added {len(ids)} chunks to the collection")

    return collection

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    ingest()
