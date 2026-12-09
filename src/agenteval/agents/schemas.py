from pydantic import BaseModel, Field


class Plan(BaseModel):
    queries: list[str] = Field(description="1-4 search queries", min_length=1, max_length=4)


class Critique(BaseModel):
    approved: bool
    issues: str = Field(default="", description="What is wrong with the draft, if anything")
    new_query: str = Field(default="", description="One extra search query, or empty")