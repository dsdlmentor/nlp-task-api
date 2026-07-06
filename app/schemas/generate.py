from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Запрос на генерацию ответа языковой моделью."""

    message: str = Field(..., min_length=1, max_length=2000, description="Вопрос пользователя")
    temperature: float = Field(0.3, ge=0.0, le=2.0, description="Острота распределения")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Порог nucleus sampling")
    max_tokens: int = Field(256, ge=1, le=1024, description="Предел длины ответа")


class GenerateResponse(BaseModel):
    """Ответ языковой модели."""

    reply: str
