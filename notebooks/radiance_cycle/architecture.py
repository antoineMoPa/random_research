"""Compatibility imports for callers of the original report generator."""
from .model_report import STAGE_LABELS, model_size, write_model_report

write_architecture = write_model_report
