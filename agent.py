import asyncio
from dotenv import load_dotenv
import chromadb
import acruxcore
from ingestion_pipeline import get_embedding

load_dotenv()


def retrieve_context(
    question: str,
    chroma_path: str,
    collection_name: str,
    top_k: int = 3
) -> str:
    

    
    client = chromadb.PersistentClient(path=chroma_path)

    
    collection = client.get_collection(collection_name)
    query_embedding = get_embedding(question)

    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )


    
    chunks = results["documents"][0]
    context = "\n\n".join(chunks)

    return context

async def ask(question: str) -> str:
    context = retrieve_context(
        question,
        chroma_path="chroma_store",
        collection_name="acrux_docs",
        top_k=3
    )
    hub = acruxcore.AcruxCore()

    
    rendered = await hub.render_prompt(
        "rag-chat",
        "production",
        {
            "context": context,
            "question": question
        }
    )

    
    result = await hub.chat(
        model="rag-model",
        messages=rendered.messages
    )

    return result.content


if __name__ == "__main__":
    question = input("Ask a question about Acrux Core: ")
    answer = asyncio.run(ask(question))
    print("\nAnswer:", answer)
