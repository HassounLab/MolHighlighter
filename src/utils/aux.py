from typing import IO


class error_logger: # should test this manually, some systems may demand a flush method to be present
                    # if an error occurs in code and the stack trace given is empty consider looking at here to commeting out the behavior of this
    """Duplicates stderr writes to both the terminal and a file.

    Attributes
    ----------
    f_err : IO
        File handle receiving a copy of every message written.
    old_stderr : IO
        Original stderr stream; messages are still forwarded here.
    """

    def __init__(self, f_err: IO, old_stderr: IO) -> None:
        """Store the file and original stderr handles.

        Parameters
        ----------
        f_err : IO
            File handle to which messages will be mirrored.
        old_stderr : IO
            Original stderr stream to preserve normal error output.
        """
        self.f_err = f_err
        self.old_stderr = old_stderr

    def write(self, message: str) -> None:
        """Write ``message`` to both the original stderr and the log file.

        Parameters
        ----------
        message : str
            Text to write.
        """
        self.old_stderr.write(message)
        self.f_err.write(message)

def log(f: IO, message: str) -> None:
    """Print ``message`` to stdout and append it to a log file.

    Parameters
    ----------
    f : IO
        Open, writable file handle for the log.
    message : str
        Text to log.
    """
    print(message)
    f.write("%s\n"%message)
