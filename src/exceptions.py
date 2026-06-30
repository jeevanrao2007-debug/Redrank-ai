from __future__ import annotations


class DataValidationError(Exception):
    """Raised when a candidate record fails validation."""


class InvalidSchemaError(Exception):
    """Raised when a schema file is malformed or unreadable."""


class DocumentReadError(Exception):
    """Raised when a .docx or other document file cannot be read."""
