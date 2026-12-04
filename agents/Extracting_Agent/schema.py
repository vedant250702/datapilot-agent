from operator import add
from typing import Annotated, List
from pydantic import BaseModel, Field

class UrlSchema(BaseModel):
    """One API link to extract."""
    url: str = Field(description="The full API url, starting with https://")
    name: str = Field(default="", description="Short snake_case file name for the saved CSV, no extension, e.g. 'github_users'")
    attempts: int = Field(default=0, description="Fetch attempts used so far (max MAX_ATTEMPTS)")
    error: str = Field(default="", description="Last error, empty if none")
    done: bool = Field(default=False, description="True once the data was fetched and converted")


class ExtractedUrlsSchema(BaseModel):
    """Structured LLM output for extract_links."""
    urls: list[UrlSchema] = Field(description="Every API link in the request, each with a file name")


class ExtractAgentState(BaseModel):
    messages: Annotated[List[str], add] = Field(default=[], description="Running log, nodes append new lines")
    user_query: str = Field(default="", description="The user's request containing one or more API links")
    urls_list: list[UrlSchema] = Field(default_factory=list, description="Links to extract, with their attempts")
    urls_cnt: int = Field(default=-1, description="Index of the current link, starts at -1; incremented in select_url")
    current_url: str = Field(default="", description="Link currently being processed")
    report: str = Field(default="", description="Final report")