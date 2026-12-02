"""Duplicate stdout/stderr into log files (terminal output is kept).

Same approach as Minerva's `using_redirected_outputs`
(minerva/pipelines/experiment.py), self-contained so it does not depend on
the installed Minerva version.
"""

import os
import re
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Optional, Union

PathLike = Union[str, os.PathLike]

# ANSI cursor movement / erase-line codes (tqdm uses them to stack nested
# bars); meaningless in a text log.
_CURSOR_CODES = re.compile(r"\x1b\[[0-9;]*[ABCDEFGKJ]")


class Tee:
    """File-like object that writes to a stream and to a file.

    Any other attribute (`isatty`, `fileno`, `encoding`, ...) is forwarded to
    the original stream, so libraries such as tqdm/Lightning behave exactly
    as if writing to the terminal.

    Progress bars redraw themselves in place with carriage returns ("\\r"),
    and Lightning's val/test bars are erased with "\\r<spaces>\\r" when they
    finish. Written as is, `cat`/`tail`/`less` replay those redraws, so the
    bars look missing from the log. With `split_carriage_returns=True` (default)
    the file gets each redraw on its own line and blank erase writes are
    dropped (as well as ANSI cursor-movement codes); the terminal output is
    unchanged.
    """

    def __init__(
        self,
        stream: IO,
        path: PathLike,
        mode: str = "a",
        split_carriage_returns: bool = True,
    ):
        self.stream = stream
        self.file = open(path, mode, encoding="utf-8", buffering=1)
        self.split_carriage_returns = split_carriage_returns
        # True while the file's current line holds a progress bar redraw
        self._in_progress_line = False

    def _file_text(self, data: str) -> str:
        if not self.split_carriage_returns:
            return data
        data = _CURSOR_CODES.sub("", data).replace("\r\n", "\n")
        if "\r" not in data:
            if data and self._in_progress_line:
                # Regular output after a bar: start it on a new line, as the
                # terminal would after the bar is erased or finished.
                self._in_progress_line = False
                return data if data.startswith("\n") else "\n" + data
            return data

        out = []
        segments = data.split("\r")
        for i, segment in enumerate(segments):
            if i == 0:
                # Text before the first "\r" continues the current line
                if segment:
                    out.append(segment)
                    self._in_progress_line = not segment.endswith("\n")
                continue
            if not segment.strip():
                continue  # erase (spaces only) or empty redraw
            if self._in_progress_line or (out and not out[-1].endswith("\n")):
                out.append("\n")
            out.append(segment.rstrip(" "))
            self._in_progress_line = not segment.endswith("\n")
        return "".join(out)

    def write(self, data: str) -> int:
        self.stream.write(data)
        if not self.file.closed:
            text = self._file_text(data)
            if text:
                self.file.write(text)
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        if not self.file.closed:
            self.file.flush()

    def close(self) -> None:
        if not self.file.closed:
            if self._in_progress_line:
                self.file.write("\n")
            self.file.close()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _rank_suffix() -> str:
    """'' for the main process, '_rank<N>' for other distributed ranks."""
    for var in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        rank = os.environ.get(var)
        if rank is not None and rank != "0":
            return f"_rank{rank}"
    return ""


def output_log_paths(log_dir: PathLike, name: str):
    """`<log_dir>/stdout_<name>[_rank<N>].log` and the matching stderr path."""
    log_dir = Path(log_dir)
    suffix = _rank_suffix()
    return (
        log_dir / f"stdout_{name}{suffix}.log",
        log_dir / f"stderr_{name}{suffix}.log",
    )


@contextmanager
def using_redirected_outputs(
    output_path: Optional[PathLike],
    error_path: Optional[PathLike],
    mode: str = "a",
    ignore: bool = False,
):
    """Tee `sys.stdout`/`sys.stderr` into `output_path`/`error_path` while the
    context is active. Uncaught exceptions are written (with traceback) to
    stderr, so they also end up in the error log, and then re-raised."""
    if ignore:
        yield
        return

    output_path, error_path = Path(output_path), Path(error_path)  # type: ignore
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_path.parent.mkdir(parents=True, exist_ok=True)

    original_stdout, original_stderr = sys.stdout, sys.stderr
    stdout_tee = Tee(original_stdout, output_path, mode)
    stderr_tee = Tee(original_stderr, error_path, mode)
    sys.stdout, sys.stderr = stdout_tee, stderr_tee
    try:
        yield
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr
            stdout_tee.close()
            stderr_tee.close()
