class PlaygroundError(Exception):
    """Base exception for the application."""

class ConfigurationError(PlaygroundError):
    """Raised when configuration is invalid."""

class InputFileError(PlaygroundError):
    """Raised when an input file cannot be read."""

class InputValidationError(PlaygroundError):
    """Raised when input data is invalid."""

class ResultWriteError(PlaygroundError):
    """Raised when results cannot be written."""

class PromptBuildError(PlaygroundError):
    """Raised when a prompt cannot be built."""

class StructuredOutputError(PlaygroundError):
    """Base exception for structured output errors."""

class EmptyModelOutputError(StructuredOutputError):
    """Raised when the model returns empty content."""

class JsonParseError(StructuredOutputError):
    """Raised when model output is not valid JSON."""

class SchemaValidationError(StructuredOutputError):
    """Raised when JSON does not match the schema."""

class ClientError(PlaygroundError):
    """Base exception for LLM client errors."""

class RetryableClientError(ClientError):
    """Base exception for retryable client failures."""

class ClientTimeoutError(RetryableClientError):
    """Raised when a request times out."""

class TransientClientError(RetryableClientError):
    """Raised for temporary service failures."""

class RateLimitClientError(RetryableClientError):
    """Raised when the provider rate limit is reached."""

class PermanentClientError(ClientError):
    """Base exception for non-retryable failures."""

class AuthenticationClientError(
    PermanentClientError
):
    """Raised when API authentication fails."""

class PermissionDeniedClientError(
    PermanentClientError
):
    """Raised when API access is denied."""

class InvalidRequestClientError(
    PermanentClientError
):
    """Raised when request parameters are invalid."""

class ModelNotFoundClientError(
    PermanentClientError
):
    """Raised when a model is unavailable."""

class RetryExhaustedError(ClientError):
    """Raised when retry attempts are exhausted."""

    def __init__(
        self,
        message: str,
        attempts: int,
        last_error: Exception | None = None,
    ) -> None:
        super().__init__(message)

        self.attempts = attempts
        self.last_error = last_error