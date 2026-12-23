"""TERN: learning human interaction behaviour for rule-governed social navigation at sea."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per process: the steps run in parallel by day, not by thread

__version__ = "1.0.0"
