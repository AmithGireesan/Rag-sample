"""Basic RAG pipeline using LangChain, FAISS, and OpenRouter."""

from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Default paths relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample.txt"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "faiss_index"

# OpenRouter endpoint and free models
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
CHAT_MODEL = "openrouter/free"

# Prompt template instructing the model to answer only from retrieved context
RAG_PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using only the context below. "
    "If the answer is not in the context, say you do not know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def load_api_key() -> str:
    """Load OPENROUTER_API_KEY from the .env file and ensure it is set."""
    # Read variables from .env into environment variables
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Add OPENROUTER_API_KEY=your-key to .env first."
        )
    return api_key


def _create_embeddings() -> OpenAIEmbeddings:
    """Create an OpenRouter-backed OpenAIEmbeddings client."""
    # check_embedding_ctx_length=False avoids OpenAI-specific tiktoken length checks on non-OpenAI models
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=load_api_key(),
        base_url=OPENROUTER_BASE_URL,
        check_embedding_ctx_length=False,
    )


def build_and_save_index(
    text_path: Path = DEFAULT_DATA_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    embeddings: Embeddings | None = None,
) -> FAISS:
    """Load a text file, split it into chunks, embed them, and save to FAISS."""
    # 1. Load the raw text document from disk
    loader = TextLoader(str(text_path), encoding="utf-8")
    documents = loader.load()

    # 2. Split the text into smaller overlapping chunks for retrieval
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # 3. Convert chunks into vectors using OpenRouter's free embedding model
    embedder = embeddings or _create_embeddings()

    # 4. Build the FAISS vector store and persist it locally
    vector_store = FAISS.from_documents(chunks, embedder)
    vector_store.save_local(str(index_dir))
    return vector_store


def load_index(
    index_dir: Path = DEFAULT_INDEX_DIR,
    embeddings: Embeddings | None = None,
) -> FAISS:
    """Load an existing FAISS index from disk."""
    embedder = embeddings or _create_embeddings()
    # allow_dangerous_deserialization is required by LangChain to load local pickle metadata
    return FAISS.load_local(
        str(index_dir),
        embedder,
        allow_dangerous_deserialization=True,
    )


def format_docs(docs: list) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def ask_question(
    question: str,
    vector_store: FAISS,
    llm: BaseChatModel | None = None,
    k: int = 3,
) -> str:
    """Retrieve relevant chunks from FAISS and generate an answer via OpenRouter."""
    # Create a retriever that fetches the top-k most similar chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    # Initialize the OpenRouter chat model (temperature=0 for factual answers)
    chat_model = llm or ChatOpenAI(
        model=CHAT_MODEL,
        api_key=load_api_key(),
        base_url=OPENROUTER_BASE_URL,
        temperature=0,
    )

    # Chain together: retrieve context -> fill prompt -> call LLM -> extract text
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | chat_model
        | StrOutputParser()
    )
    return rag_chain.invoke(question)
