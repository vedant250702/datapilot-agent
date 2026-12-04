from operator import add
from typing import Annotated, List
from pydantic import BaseModel, Field


class FilesListSchema(BaseModel):
    """One CSV file that needs to be modified."""
    name: str = Field(description="CSV file name, e.g. 'sales.csv'")
    rows: int = Field(default=0, description="Total number of rows in the ORIGINAL file (used by the row-loss guard)")
    cols: int = Field(default=0, description="Total number of columns in the original file")
    dtypes: dict[str, str] = Field(default_factory=dict, description="Column name to dtype mapping, e.g. {'amount': 'float64'}")
    done: bool = Field(default=False, description="True once all cleaning steps for this file are finished and the file is saved")


class TransformingAgentState(BaseModel):
    # history
    messages: Annotated[List[str], add] = Field(
        default=[],
        description="Running log of what has happened. Each node sets only its NEW lines and LangGraph appends them",
    )

    # input
    user_query: str = Field(default="", description="The user's request, e.g. 'Clean all sales data'")

    # files to modify
    files_list: list[FilesListSchema] = Field(default_factory=list, description="CSV files selected for modification")
    files_cnt: int = Field(default=-1, description="Index of the current file, starts at -1; incremented in select_file")
    current_file: str = Field(default="", description="Name of the file currently being processed")

    # profile
    profile_text: str = Field(default="", description="Profile of the original file: info(), describe(), categorical uniques, nulls, duplicates (log only)")

    # output
    report: str = Field(default="", description="Final report")


class SelectedFilesSchema(BaseModel):
    """Structured LLM output for store_file_names."""
    files: list[str] = Field(description="Names of the CSV files that need to be modified, exactly as listed")