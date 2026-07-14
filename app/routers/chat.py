from fastapi import APIRouter

from app.core.llm import get_llm_client
from app.core.retriever import get_retriever
from app.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])

RAG_SYSTEM_PROMPT = (
    "Answer the user's question using ONLY the provided context chunks. "
    "If the context does not contain the answer, say you don't know."
)


@router.post("", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Plain RAG endpoint: retrieve top_k chunks, stuff them into the
    prompt, and ask Claude to answer strictly from that context."""
    retriever = get_retriever()
    llm = get_llm_client()

    hits = retriever.search(payload.message, top_k=payload.top_k)
    context = "\n\n".join(f"[{i}] {hit['text']}" for i, hit in enumerate(hits))

    prompt = f"Context:\n{context}\n\nQuestion: {payload.message}"
    answer = llm.simple_answer(system=RAG_SYSTEM_PROMPT, user_message=prompt)

    return ChatResponse(answer=answer, sources=hits)