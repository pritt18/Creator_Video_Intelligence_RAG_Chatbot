from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class VideoRequest(BaseModel):
    video_a_url: str = Field(..., min_length=5, max_length=500)
    video_b_url: str = Field(..., min_length=5, max_length=500)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="default", max_length=64, pattern=r"^[A-Za-z0-9_-]{1,64}$")

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned

    @field_validator("thread_id", mode="before")
    @classmethod
    def normalize_thread_id(cls, value: str) -> str:
        cleaned = (value or "").strip()
        return cleaned or "default"


class UpdateMetricsRequest(BaseModel):
    video_id: Literal["A", "B"]
    views: Optional[int] = Field(default=None, ge=0)
    likes: Optional[int] = Field(default=None, ge=0)
    comments: Optional[int] = Field(default=None, ge=0)
    follower_count: Optional[int] = Field(default=None, ge=0)
    creator: Optional[str] = Field(default=None, max_length=120)
    title: Optional[str] = Field(default=None, max_length=300)
