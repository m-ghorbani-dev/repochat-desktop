"""Local answer model contracts and runtime adapters."""

from app.models.chat import (
    AnswerCandidate,
    ChatModel,
    ChatModelSlots,
    GenerationEvent,
    GenerationRequest,
    LocalChatConfig,
    LocalChatModel,
    PromptMode,
    TransformersBackend,
)

__all__ = [
    "AnswerCandidate", "ChatModel", "ChatModelSlots", "GenerationEvent", "GenerationRequest",
    "LocalChatConfig", "LocalChatModel", "PromptMode", "TransformersBackend",
]
