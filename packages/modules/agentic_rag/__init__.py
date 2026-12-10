"""Core Agentic RAG module (bounded 2-step Decision + ordinal +-2 expansion)."""

from .calculator import CalculationError, needs_calculation, safe_calculate
from .context import Context, pack_context
from .expand import expand_by_ordinal
from .mcq import extract_selected_option, parse_mcq_message, resolve_mcq_input
from .prompts import AGENTIC_PROMPT_VERSION, build_decision_messages, build_final_messages
from .schemas import ChatRequest, Decision, FinalAnswer, Question
from .service import AgenticChatService, AgenticRAG

__all__ = [
    "AGENTIC_PROMPT_VERSION",
    "AgenticChatService",
    "AgenticRAG",
    "CalculationError",
    "ChatRequest",
    "Context",
    "Decision",
    "FinalAnswer",
    "Question",
    "build_decision_messages",
    "build_final_messages",
    "expand_by_ordinal",
    "extract_selected_option",
    "needs_calculation",
    "parse_mcq_message",
    "resolve_mcq_input",
    "safe_calculate",
]
