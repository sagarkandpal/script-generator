#so now we are creating a graph
#and the first thing you create a state

import os

#1 - typed DICT

from typing import TypedDict

class State(TypedDict):
    topic: str
    summary: str
    score: int


#2 - pydantic approach - it is good at data validation and type checking it

from pydantic import BaseModel, field_validator

class State(BaseModel):
    topic: str
    summary: str
    score: int

    @field_validator
    def score_positive(cls, value):
        if value < 0:
            raise ValueError("score must be positive")


#3 - python dataclasses
#standard python dataclass but it is used very rarely

from dataclasses import dataclass, field

@dataclass
class state:
    topic: str
    summary: str
    messages: list = field(default_factory=list)


#4 - using your base langraph

from langgraph.graph import MessageState

class State(MessageState):
    # messages field is already included with add_messages reducer
    # just add your extra fields
    user_name: str
    language: str
