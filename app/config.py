"""
Configuration management for the AI service using Pydantic settings.
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Server settings
    app_name: str = "InsightWeave AI Service"
    app_version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Model settings
    model_name: str = "google/flan-t5-base"
    device: str = "cuda"  # Use "cpu" if no GPU available
    max_length: int = 150
    min_length: int = 50
    max_input_tokens: int = 1024
    
    # Performance settings
    batch_size: int = 1
    num_beams: int = 4
    temperature: float = 1.0
    
    # CORS settings
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8080"]
    
    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
