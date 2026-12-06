from typing import List
from pydantic import BaseModel, Field


class LoadPlanSchema(BaseModel):
    """Structured LLM output for plan_load."""
    folder: str = Field(default="", description="Folder inside the sandbox that holds the cleaned CSVs, e.g. 'cleaned' or 'custom_name'. Empty if the request names none")
    files: list[str] = Field(default_factory=list, description="CSV file names the request wants loaded, e.g. ['clean_sales.csv']. Empty means every CSV in the folder")


class LoadFileSchema(BaseModel):
    """One CSV to load into PostgreSQL."""
    name: str = Field(default="", description="CSV file name, e.g. 'clean_sales.csv'")
    table: str = Field(default="", description="PostgreSQL table name, e.g. 'sales'")
    rows: int = Field(default=0, description="Rows inserted")
    attempts: int = Field(default=0, description="Load attempts used so far (max MAX_ATTEMPTS)")
    error: str = Field(default="", description="Last error, empty if none")
    done: bool = Field(default=False, description="True once the table is created and all rows are inserted")


class LoaderAgentState(BaseModel):
    # history
    messages: List[str] = Field(default_factory=list, description="Running log, nodes write state.messages = state.messages + [...]")

    # input
    user_query: str = Field(default="", description="The task text, may name a folder and files")

    # plan
    load_dir: str = Field(default="", description="Resolved absolute folder the CSVs are read from")
    wanted: list[str] = Field(default_factory=list, description="File names the request asked for, empty = all")

    # files to load
    files_list: list[LoadFileSchema] = Field(default_factory=list, description="CSVs to load")
    files_cnt: int = Field(default=-1, description="Index of the current file, starts at -1; incremented in select_file")
    current_file: str = Field(default="", description="File currently being loaded")

    # output
    report: str = Field(default="", description="Final report: names the folder, files and tables")