"""MaAI-NodDet: nod detection from video and speech, offline (annotation) and online (real time)."""
from .decode import Segment, segments
from .hub import load_model
from .io import NodInput, NodOutput
from .offline import NodAnnotator
from .online import NodDetector

__version__ = "0.1.1"
__all__ = ["NodAnnotator", "NodDetector", "NodInput", "NodOutput", "Segment", "load_model", "segments"]
