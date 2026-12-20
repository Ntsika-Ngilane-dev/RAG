from fastapi import FastAPI, HTTPException
from openai import APIError
from pydantic import BaseModel, Field, field_validator

from rag_assistant.service import RAGService


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank.")
        return value


class AskResponse(BaseModel):
    answer: str
    source: str


def create_app(rag_service: RAGService | None = None) -> FastAPI:
    application = FastAPI(
        title="Student Handbook Assistant",
        description="Answers student questions using the provided handbook.",
        version="1.0.0",
    )
    application.state.rag_service = rag_service

    @application.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        service = application.state.rag_service
        if service is None:
            service = RAGService()
            application.state.rag_service = service
        try:
            result = service.ask(request.question.strip())
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except APIError as error:
            raise HTTPException(
                status_code=502,
                detail="The answer service is temporarily unavailable.",
            ) from error
        return AskResponse(**result)

    return application


app = create_app()
