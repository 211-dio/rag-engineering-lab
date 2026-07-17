class PlaygroundError(Exception):
    """Base exception for the application."""

class ConfigurationError(PlaygroundError):
    """Raised when application configuration is invalid."""

class InputFileError(PlaygroundError):
    """Raised when the input file cannot be read."""

class InputValidationError(PlaygroundError):
    """Raised when input data does not satisfy the schema."""

class ClientError(PlaygroundError):
    """Raised when the model client fails."""

class ResultWriteError(PlaygroundError):
    """Raised when results cannot be written to disk."""