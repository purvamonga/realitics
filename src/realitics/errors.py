"""Error taxonomy. Each maps to a structured failure, never a silent verdict."""


class RealiticsError(Exception):
    code = "unknown"


class CorruptMediaError(RealiticsError):
    code = "corrupt_media"


class UnsupportedFormatError(RealiticsError):
    code = "unsupported_format"


class NoAudioError(RealiticsError):
    code = "no_audio"


class NoFaceError(RealiticsError):
    code = "no_face"


class ClipTooShortError(RealiticsError):
    code = "clip_too_short"


class ModelLoadError(RealiticsError):
    code = "model_load"


class InputNotFoundError(RealiticsError):
    code = "input_not_found"


class FileTooLargeError(RealiticsError):
    code = "file_too_large"


class ToolMissingError(RealiticsError):
    code = "tool_missing"


class FrameTimingError(RealiticsError):
    code = "frame_timing_unknown"
