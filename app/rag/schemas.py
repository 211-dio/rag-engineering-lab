from pydantic import BaseModel, Field

class Document(BaseModel):
    """One normalized source document."""

    document_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    content: str = Field(min_length=1)
    metadata: dict[str, str] = Field(
        default_factory=dict
    )

class Chunk(BaseModel):
    """One retrievable document chunk."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    content: str = Field(min_length=1)
    position: int = Field(ge=0)
    metadata: dict[str, str] = Field(
        default_factory=dict
    )