"""Esoxs: handwritten text recognition engine. No trained weights ship with it."""

from esoxs.core.detection import Box
from esoxs.core.pipeline import HandwritingRecognizer, Line, Result
from esoxs.models.registry import ModelNotFoundError

__all__ = ["Box", "HandwritingRecognizer", "Line", "ModelNotFoundError", "Result"]
__version__ = "0.1.0"
