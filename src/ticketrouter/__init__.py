"""Support Ticket Router & Response Drafter.

Classify a support ticket, route it with deterministic rules, retrieve
relevant help-center articles, and draft a grounded first response.
"""
from .models import Ticket, PipelineResult
from .pipeline import process

__all__ = ["Ticket", "PipelineResult", "process"]
__version__ = "0.1.0"
