"""Agent orchestrator: ties the LLM wrapper and retriever together and
supports Claude's native tool-calling loop.

This is the "orchestration" piece of the framework — it decides when the
model needs to call a tool (currently: search_documents), executes the
tool, feeds the result back, and loops until the model produces a final
text answer or a max-iteration guard trips.
"""
from __future__ import annotations

import json
import logging

from app.core.llm import LLMClient, get_llm_client
from app.core.retriever import Retriever, get_retriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are MiniAI, an internal assistant. When the user asks something that "
    "might be answered by indexed documents, call the search_documents tool "
    "before answering. Cite which chunks you used. If no relevant document is "
    "found, say so honestly instead of guessing."
)

SEARCH_TOOL = {
    "name": "search_documents",
    "description": "Search the indexed document store for text relevant to a query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "top_k": {"type": "integer", "description": "Number of results to return.", "default": 4},
        },
        "required": ["query"],
    },
}


class Agent:
    def __init__(self, llm: LLMClient | None = None, retriever: Retriever | None = None):
        self.llm = llm or get_llm_client()
        self.retriever = retriever or get_retriever()

    def _run_tool(self, name: str, tool_input: dict) -> str:
        if name == "search_documents":
            hits = self.retriever.search(tool_input["query"], top_k=tool_input.get("top_k", 4))
            return json.dumps(hits)
        raise ValueError(f"Unknown tool: {name}")

    def run(self, user_message: str, max_iterations: int = 4) -> dict:
        """Runs the tool-use loop and returns the final answer plus the
        trace of tool calls made, so the API layer can surface both."""
        messages: list[dict] = [{"role": "user", "content": user_message}]
        trace: list[dict] = []

        for _ in range(max_iterations):
            response = self.llm.complete(
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=[SEARCH_TOOL],
            )

            if response.stop_reason != "tool_use":
                final_text = "".join(b.text for b in response.content if b.type == "text")
                return {"answer": final_text, "trace": trace}

            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                tool_output = self._run_tool(block.name, block.input)
                trace.append({"tool": block.name, "input": block.input})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": tool_output,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        return {"answer": "Max tool-use iterations reached without a final answer.", "trace": trace}