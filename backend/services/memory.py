"""
Conversation memory service for managing multi-turn chat history.
"""
from __future__ import annotations

import threading
import uuid
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Lazy imports – these models are created by the models worker.
# We import at function/method level where needed so this module can be
# imported even before the models package is fully materialised.
# ---------------------------------------------------------------------------


def _get_chat_message_cls():
    from backend.models.chat import ChatMessage  # type: ignore
    return ChatMessage


def _get_conversation_state_cls():
    from backend.models.chat import ConversationState  # type: ignore
    return ConversationState


class ConversationMemory:
    """Thread-safe in-memory conversation store (singleton)."""

    _instance: Optional["ConversationMemory"] = None
    _lock: threading.Lock = threading.Lock()

    # ------------------------------------------------------------------
    # Singleton
    # ------------------------------------------------------------------

    def __new__(cls) -> "ConversationMemory":
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._store: Dict[str, object] = {}  # conv_id -> ConversationState
                instance._store_lock = threading.Lock()
                cls._instance = instance
        return cls._instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self, conversation_id: Optional[str]) -> object:  # -> ConversationState
        """Return existing state or create a new one.

        If *conversation_id* is None a fresh UUID is generated.
        """
        ConversationState = _get_conversation_state_cls()

        if conversation_id is None:
            conversation_id = str(uuid.uuid4())

        with self._store_lock:
            if conversation_id not in self._store:
                self._store[conversation_id] = ConversationState(
                    conversation_id=conversation_id,
                    messages=[],
                )
            return self._store[conversation_id]

    def add_message(self, conversation_id: str, message) -> None:  # message: ChatMessage
        """Append *message* to the conversation's history."""
        state = self.get_or_create(conversation_id)
        with self._store_lock:
            state.messages.append(message)

    def get_history(
        self,
        conversation_id: str,
        max_messages: int = 10,
    ) -> list:  # List[ChatMessage]
        """Return the last *max_messages* messages (sliding window)."""
        with self._store_lock:
            if conversation_id not in self._store:
                return []
            messages = self._store[conversation_id].messages
            return list(messages[-max_messages:])

    def get_context_string(self, conversation_id: str) -> str:
        """Return recent history formatted for LLM context injection."""
        history = self.get_history(conversation_id)
        lines: List[str] = []
        for msg in history:
            role = getattr(msg, "role", "unknown")
            content = getattr(msg, "content", "")
            if role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
        return "\n".join(lines)

    def clear(self, conversation_id: str) -> None:
        """Remove all messages for a conversation."""
        with self._store_lock:
            if conversation_id in self._store:
                self._store[conversation_id].messages.clear()

    def list_conversations(self) -> List[str]:
        """Return all known conversation IDs."""
        with self._store_lock:
            return list(self._store.keys())


# Module-level singleton accessor
def get_conversation_memory() -> ConversationMemory:
    return ConversationMemory()
