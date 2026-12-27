"""How much of your documents can your RAG not see?"""

from .core import DocumentReport, Lost, Report, check
from .chunks import load_chroma, load_jsonl
from .errors import RagblindError
from .model import Model

__all__ = ["DocumentReport", "Lost", "Model", "RagblindError", "Report", "check", "load_chroma", "load_jsonl"]
__version__ = "0.1.0"
