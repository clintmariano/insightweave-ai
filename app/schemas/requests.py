"""
Pydantic models for API requests and responses.
"""
from pydantic import BaseModel, Field
from typing import Optional


class SummarizeRequest(BaseModel):
    """Request model for text summarization."""
    
    text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="The text to summarize"
    )
    max_length: Optional[int] = Field(
        default=150,
        ge=50,
        le=500,
        description="Maximum length of the summary in tokens"
    )
    min_length: Optional[int] = Field(
        default=50,
        ge=10,
        le=200,
        description="Minimum length of the summary in tokens"
    )
    style: Optional[str] = Field(
        default="concise",
        description="Summary style: concise, detailed, or bullet_points"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "This is a long document that needs to be summarized...",
                "max_length": 150,
                "min_length": 50,
                "style": "concise"
            }
        }


class SummarizeResponse(BaseModel):
    """Response model for text summarization."""
    
    summary: str = Field(..., description="The generated summary")
    model_name: str = Field(..., description="Name of the model used")
    latency_ms: int = Field(..., description="Processing time in milliseconds")
    input_length: int = Field(..., description="Length of input text in characters")
    summary_length: int = Field(..., description="Length of summary in characters")
    style: str = Field(default="concise", description="Summary style used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "summary": "This document discusses key findings...",
                "model_name": "google/flan-t5-base",
                "latency_ms": 1250,
                "input_length": 5000,
                "summary_length": 250,
                "style": "concise"
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str = Field(default="healthy", description="Service health status")
    app_name: str
    version: str
    model_loaded: bool = Field(..., description="Whether the AI model is loaded")
    device: str = Field(..., description="Device being used (cpu/cuda)")
