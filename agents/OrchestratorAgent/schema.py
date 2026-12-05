from operator import add
from typing import Annotated, List, Literal
from pydantic import BaseModel, Field


class CompletedTaskSchema(BaseModel):
    """One finished task, written after an agent runs."""
    agent: str = Field(description="Agent that ran, e.g. 'extractor'")
    summary: str = Field(description="Short note of what it did, including folders and files it created")
    success: bool = Field(default=True, description="False if the agent failed or did nothing useful")


class NextStepSchema(BaseModel):
    """Structured LLM output of the decider."""
    agent: Literal["extractor", "transformer", "loader", "sql_analyst", "finish"] = Field(
        description="The agent to run next, or 'finish' when nothing more is needed")
    guidance: str = Field(default="", description="Short note for that agent: what is already done, which folders or files were created, and what it must do now")
    remaining: list[str] = Field(default_factory=list, description="Tasks still needed after this step")
    reason: str = Field(default="", description="One sentence on why this agent is next")


class OrchestratorState(BaseModel):
    # history
    messages: Annotated[List[str], add] = Field(default=[], description="Running log, nodes append new lines")

    # input
    user_query: str = Field(default="", description="The user's original request")

    # progress picture, read by the decider
    completed: Annotated[List[CompletedTaskSchema], add] = Field(default=[], description="Tasks finished so far, oldest first")
    remaining: list[str] = Field(default_factory=list, description="What is still needed; overwritten by the decider")
    guidance: str = Field(default="", description="Latest short note for the next agent; overwritten by the decider")
    next_agent: str = Field(default="", description="Agent chosen by the decider, or 'finish'")

    # loop guard
    step_cnt: int = Field(default=0, description="Agents run so far; capped at MAX_STEPS")

    # output
    final_report: str = Field(default="", description="Final report")