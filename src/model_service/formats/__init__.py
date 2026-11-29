"""Data formats: the named, versioned file shapes a pipeline's output is written in.

One light module per format holds its media type (a vendor type with a
`version` parameter), a dataclass of its contents, a writer and `read`,
and a docstring that is its reference page. A value type names the format its
output is written in; publishers, the standalone provider and callers'
notebooks read it with the same module. A layout change bumps the version, and
readers refuse versions they don't know.
"""
