"""Open a released data file, transparently handling gzip.

The corpus is distributed gzipped. Token sentences compress to 23% of their
size, which is the difference between a 2.4 GB download and a 560 MB one, and
the per-pseudo-bulk tables compress to between 5% and 12%. The model checkpoint
is not compressed: float weights reach only 93%, so gzipping it would cost a
decompression step and save nothing.

Every reader of those files goes through here, so a path ending in .gz and the
same path uncompressed are interchangeable. Without this the released code
cannot read the released data, which is the failure mode the gzipping would
otherwise introduce.
"""
import gzip


def open_text(path, mode="rt", newline=None):
    """Open a text file for reading, decompressing when the name ends in .gz."""
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    if "b" in mode:
        return opener(path, mode)
    return opener(path, mode, encoding="utf-8", newline=newline)
