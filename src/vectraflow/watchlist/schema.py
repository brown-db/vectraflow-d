"""Public request types. No inference endpoints or credentials belong here."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "watchlist.v1"
CUBA_QUESTION = (
    "Is this news article important as Cuba–United States relations coverage?\n"
    "Yes for a concrete diplomatic, travel, or policy development (flights, cruises, an official visit, the embargo).\n"
    "No if it is not about Cuba–US relations, or only a passing mention."
)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    name: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=2000)


def default_questions():
    return [Question(id="cuba-us", name="Cuba–US relations", question=CUBA_QUESTION)]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["recorded", "live", "fake"] = "recorded"
    questions: list[Question] = Field(default_factory=default_questions, min_length=1, max_length=2)
    k: int = Field(default=3, ge=1, le=10, strict=True)
    eligibility_threshold: float = Field(default=.5, ge=0, le=1)
    replay_speed: float = Field(default=4, ge=.1, le=1000)

    @model_validator(mode="after")
    def unique_questions(self):
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("question IDs must be unique")
        if len({q.question for q in self.questions}) != len(self.questions):
            raise ValueError("question texts must be unique")
        return self
