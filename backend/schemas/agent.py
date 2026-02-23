from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ChatRole = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    role: ChatRole
    content: str


class ChatTurnRequest(BaseModel):
    question: str = Field(min_length=1)
    history: List[ChatMessage] = Field(default_factory=list)
    max_steps: Optional[int] = Field(default=None, ge=1, le=10)
    debug: bool = False


class ToolTrace(BaseModel):
    step: int
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    success: bool
    text: str
    artifacts: List[str] = Field(default_factory=list)
    error: Optional[Dict[str, Any]] = None
    data: Dict[str, Any] = Field(default_factory=dict)


class ChatImage(BaseModel):
    artifact_id: str
    plane: Optional[str] = None
    index: Optional[int] = None
    target: Optional[str] = None
    variant: Literal["raw", "overlay"] = "raw"
    caption: Optional[str] = None


class ChatTurnResponse(BaseModel):
    case_id: str
    answer: str
    images: List[ChatImage] = Field(default_factory=list)
    response_mode: Literal["free_chat", "general"] = "free_chat"
    grounding_status: Literal["grounded", "partial", "insufficient"] = "grounded"
    safety_flags: List[str] = Field(default_factory=list)
    tool_traces: List[ToolTrace] = Field(default_factory=list)
    raw_model_response: Optional[str] = None
