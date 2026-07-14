from fastapi import APIRouter

from app.core.retriever import get_retriever
from app.schemas import DocumentIn, DocumentIndexed

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentIndexed)
def index_document(payload: DocumentIn) -> DocumentIndexed:
    retriever = get_retriever()
    chunks = retriever.index_document(payload.doc_id, payload.text, payload.metadata)
    return DocumentIndexed(doc_id=payload.doc_id, chunks_indexed=chunks)