import os
from typing import List

import faiss
from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.readers.file import DocxReader, PDFReader
from llama_index.vector_stores.faiss import FaissVectorStore


PERSIST_DIR = "storage"
FAISS_PATH = os.path.join(PERSIST_DIR, "faiss.index")
DATA_DIR = "data"
EMBEDDING_DIMENSION = 1536


def load_environment() -> None:
    """Load environment variables and validate required settings."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")


def configure_models() -> None:
    """Configure LLM, embedding model, and chunking settings."""
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.node_parser = SentenceSplitter(chunk_size=500, chunk_overlap=80)


def load_documents(data_dir: str = DATA_DIR) -> List:
    """Load supported documents from the local data directory."""
    documents = SimpleDirectoryReader(
        input_dir=data_dir,
        recursive=True,
        required_exts=[".pdf", ".docx"],
        file_extractor={
            ".docx": DocxReader(),
            ".pdf": PDFReader(),
        },
    ).load_data()

    #print(f"Loaded {len(documents)} documents.")
    #for doc in documents:
        #print("FILE:", doc.metadata.get("file_name"))

    return documents


def build_new_index(documents: List) -> VectorStoreIndex:
    """Create a new FAISS-backed vector index from documents and persist it."""
    print("Creating new index...")

    faiss_index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
    )

    os.makedirs(PERSIST_DIR, exist_ok=True)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    faiss.write_index(faiss_index, FAISS_PATH)

    print("Index saved to disk.")
    return index


def load_existing_index() -> VectorStoreIndex:
    """Load an existing persisted FAISS-backed vector index."""
    #print("Loading existing index...")

    faiss_index = faiss.read_index(FAISS_PATH)
    vector_store = FaissVectorStore(faiss_index=faiss_index)

    storage_context = StorageContext.from_defaults(
        persist_dir=PERSIST_DIR,
        vector_store=vector_store,
    )

    index = load_index_from_storage(storage_context)
    #print("Index loaded successfully.")
    return index


def get_or_create_index(documents: List) -> VectorStoreIndex:
    """Return an existing persisted index or build a new one."""
    if os.path.exists(FAISS_PATH):
        return load_existing_index()
    return build_new_index(documents)


def create_query_engine(index: VectorStoreIndex, similarity_top_k: int = 5):
    """Create a query engine from the vector index."""
    return index.as_query_engine(similarity_top_k=similarity_top_k)


def ask_question(query_engine, question: str):
    """Run a question against the query engine."""
    return query_engine.query(question)


def print_response(question: str, response) -> None:
    """Pretty-print the response and source snippets."""
    print("\nQUESTION:")
    print(question.strip())

    print("\nANSWER:")
    print(str(response))

    print("\nTOP SOURCES:")
    for i, node in enumerate(response.source_nodes, start=1):
        metadata = node.node.metadata
        snippet = node.node.text[:300].replace("\n", " ")

        print(f"\nSource {i}")
        print("Score:", node.score)
        print("File:", metadata.get("file_name"))
        print("Snippet:", snippet)


def run_demo_question() -> None:
    """Run the current demo flow with one test question."""
    load_environment()
    configure_models()

    documents = load_documents()
    index = get_or_create_index(documents)
    query_engine = create_query_engine(index)

    question = (
        "Which vendors are high risk based on contract terms, "
        "policy rules, and financial indicators?"
    )

    response = ask_question(query_engine, question)
    print_response(question, response)

def run_terminal_chatbot() -> None:
    """Run an interactive terminal chatbot loop."""
    load_environment()
    configure_models()

    documents = load_documents()
    index = get_or_create_index(documents)
    query_engine = create_query_engine(index)

    print("\nEnterprise Knowledge Chatbot is ready.")
    print("Type your question and press Enter.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Chatbot: Goodbye.")
            break

        if not question:
            print("Chatbot: Please enter a question.")
            continue

        try:
            response = ask_question(query_engine, question)
            print_response(question, response)
        except Exception as e:
            print(f"Chatbot: Error while processing question: {e}")

if __name__ == "__main__":
#    run_demo_question()
    run_terminal_chatbot()