"""
Hugging Face-based summarization model for text generation.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import Optional
import logging
from ..config import Settings

logger = logging.getLogger(__name__)


class SummarizationModel:
    """Wrapper for Hugging Face summarization model with GPU support."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_name = settings.model_name
        self.device = self._get_device(settings.device)
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSeq2SeqLM] = None
        self.pipeline = None
        self._is_loaded = False
        logger.info(f"Initializing SummarizationModel with {self.model_name} on {self.device}")

    def _get_device(self, preferred_device: str) -> str:
        if preferred_device == "cuda" and torch.cuda.is_available():
            device = "cuda:0"
            logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA version: {torch.version.cuda}")
        else:
            device = "cpu"
            if preferred_device == "cuda":
                logger.warning("CUDA requested but not available. Falling back to CPU.")
        return device

    def load_model(self):
        if self._is_loaded:
            logger.info("Model already loaded")
            return
        try:
            logger.info(f"Loading tokenizer: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            logger.info(f"Loading model: {self.model_name}")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32
            )
            self.model.to(self.device)
            logger.info(f"Model moved to {self.device}")
            self.pipeline = pipeline(
                "summarization",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device.startswith("cuda") else -1
            )
            self._is_loaded = True
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise RuntimeError(f"Failed to load model: {str(e)}")

    def is_loaded(self) -> bool:
        return self._is_loaded

    def _chunk_text(self, text: str, max_tokens: int = 1024) -> list[str]:
        if not self.tokenizer:
            raise RuntimeError("Tokenizer not loaded")
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= max_tokens:
            return [text]
        chunks = []
        words = text.split()
        current_chunk = []
        current_length = 0
        for word in words:
            word_tokens = self.tokenizer.encode(word, add_special_tokens=False)
            if current_length + len(word_tokens) > max_tokens:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_length = len(word_tokens)
            else:
                current_chunk.append(word)
                current_length += len(word_tokens)
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks

    def generate_summary(self, text: str, max_length: int = 150, min_length: int = 50, style: str = "concise") -> str:
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")
        try:
            chunks = self._chunk_text(text, self.settings.max_input_tokens)
            chunk_summaries = []
            for i, chunk in enumerate(chunks):
                logger.info(f"Summarizing chunk {i+1}/{len(chunks)}")
                prefix = self._get_style_prefix(style)
                input_text = f"{prefix}{chunk}"
                summary = self.pipeline(
                    input_text,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=self.settings.num_beams,
                    temperature=self.settings.temperature,
                    do_sample=False,
                    early_stopping=True
                )[0]["summary_text"]
                chunk_summaries.append(summary)
            if len(chunk_summaries) > 1:
                combined_text = " ".join(chunk_summaries)
                final_summary = self.pipeline(
                    f"summarize: {combined_text}",
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=self.settings.num_beams,
                    do_sample=False
                )[0]["summary_text"]
            else:
                final_summary = chunk_summaries[0]
            logger.info(f"Generated summary: {len(final_summary)} characters")
            return final_summary.strip()
        except Exception as e:
            logger.error(f"Summary generation failed: {str(e)}")
            raise RuntimeError(f"Summary generation failed: {str(e)}")

    def _get_style_prefix(self, style: str) -> str:
        prefixes = {
            "concise": "summarize: ",
            "detailed": "provide a detailed summary: ",
            "bullet_points": "create bullet points: "
        }
        return prefixes.get(style, "summarize: ")

    def unload_model(self):
        if self._is_loaded:
            logger.info("Unloading model")
            self.model = None
            self.tokenizer = None
            self.pipeline = None
            self._is_loaded = False
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
                logger.info("CUDA cache cleared")
