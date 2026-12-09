"""Controlled failures raised by the NLU integration."""


class NLUServiceError(Exception):
    """Base error safe to handle at the conversation API boundary."""

    code = "nlu_error"


class NLUConfigurationError(NLUServiceError):
    """Required NLU configuration, such as a Gemini API key, is missing."""

    code = "configuration_error"


class NLUTimeoutError(NLUServiceError):
    """The Gemini request exceeded its configured timeout."""

    code = "timeout"


class NLURateLimitError(NLUServiceError):
    """Gemini rejected the request due to a rate or quota limit."""

    code = "rate_limit"


class NLUNetworkError(NLUServiceError):
    """The Gemini request failed due to a network or API error."""

    code = "api_error"


class NLUInvalidOutputError(NLUServiceError):
    """Gemini returned empty, malformed, or schema-invalid output."""

    code = "invalid_output"
