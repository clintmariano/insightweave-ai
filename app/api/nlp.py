"""
NLP API endpoints for summarization and other NLP tasks.
"""
from fastapi import APIRouter, HTTPException, Depends
from typing import Annotated
import time
import logging

from ..schemas import SummarizeRequest, SummarizeResponse
from ..models import SummarizationModel
from ..config import get_settings, Settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/nlp", tags=["NLP"])

# Global model instance (loaded on startup)
summarization_model: SummarizationModel | None = None


def get_model() -> SummarizationModel:
    """Dependency to get the loaded summarization model."""
    if summarization_model is None or not summarization_model.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service is initializing."
        )
    return summarization_model


def initialize_model(settings: Settings):
    """Initialize and load the summarization model on startup."""
    global summarization_model
    logger.info("Initializing summarization model...")
    summarization_model = SummarizationModel(settings)
    summarization_model.load_model()
    logger.info("Summarization model loaded and ready")


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_text(
    request: SummarizeRequest,
    model: Annotated[SummarizationModel, Depends(get_model)]
) -> SummarizeResponse:
    """
    Generate a summary of the provided text.
    
    Args:
        request: The summarization request containing text and parameters
        model: The loaded summarization model (injected)
        
    Returns:
        SummarizeResponse containing the generated summary and metadata
    """
    try:
        logger.info(f"Received summarization request: {len(request.text)} chars, style={request.style}")
        
        # Record start time
        start_time = time.time()
        
        # Generate summary
        summary = model.generate_summary(
            text=request.text,
            max_length=request.max_length or 150,
            min_length=request.min_length or 50,
            style=request.style or "concise"
        )
        
        # Calculate latency
        latency_ms = int((time.time() - start_time) * 1000)
        
        logger.info(f"Summary generated in {latency_ms}ms")
        
        return SummarizeResponse(
            summary=summary,
            model_name=model.model_name,
            latency_ms=latency_ms,
            input_length=len(request.text),
            summary_length=len(summary),
            style=request.style or "concise"
        )
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        logger.error(f"Runtime error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")
