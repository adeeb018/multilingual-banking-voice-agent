"""Errors shared by document parsers."""


class DocumentLoadError(ValueError):
    """Raised when a source document cannot be parsed safely."""