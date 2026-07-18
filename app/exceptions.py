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

class ClientError(PlaygroundError):
    """Base exception for LLM client failures."""

class RetryableClientError(ClientError):
    """Base exception for retryable failures."""

class ClientTimeoutError(RetryableClientError):
    """Raised when an LLM request times out."""

class TransientClientError(RetryableClientError):
    """Raised for temporary provider failures."""

class RateLimitClientError(RetryableClientError):
    """Raised when API rate limiting occurs."""

class PermanentClientError(ClientError):
    """Raised for non-retryable provider failures."""

class AuthenticationClientError(
    PermanentClientError
):
    """Raised when API authentication fails."""

class InvalidRequestClientError(
    PermanentClientError
):
    """Raised when an API request is invalid."""

class PermissionDeniedClientError(
    PermanentClientError
):
    """Raised when API access is denied."""

class ModelNotFoundClientError(
    PermanentClientError
):
    """Raised when the requested model is unavailable."""

class RetryExhaustedError(ClientError):
    """Raised when all retry attempts are exhausted."""

    def __init__(
        self,
        message: str,
        attempts: int,
        last_error: Exception | None = None,
    ) -> None:
        super().__init__(message)

        self.attempts = attempts
        self.last_error = last_error