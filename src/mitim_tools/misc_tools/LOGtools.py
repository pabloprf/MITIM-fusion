import re
import os
import sys
import datetime
import warnings
import contextlib
import logging
import threading
from IPython import embed

# Paramiko shows some deprecation warnings that are not relevant
# https://github.com/paramiko/paramiko/issues/2419
warnings.filterwarnings(action='ignore', module='.*paramiko.*')
logging.getLogger("paramiko").setLevel(logging.WARNING)

# Suppress only the "divide by zero" warning (PROFILEStools relevant)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero encountered in divide")

def printMsg(*args, typeMsg=""):
    """
    Print messages with different colors (blue-red is better for colorblind)
    It also accounts for verbosity
    """

    # Take into account the verbose level
    from mitim_tools.misc_tools.CONFIGread import read_verbose_level

    verbose = read_verbose_level()

    if verbose == 0:
        return True
    else:

        # -----------------------------------------------------------------------------
        # Define colors
        # -----------------------------------------------------------------------------

        # Info (about a choice or something found): Blue
        if typeMsg == "i":
            extra = "\u001b[34m"
        # Warning (about something to be careful about, even if chosen): Red
        elif typeMsg == "w":
            extra = "\u001b[31;1m [*WARNING*] "
        # Question or something that is stopped
        elif typeMsg == "q":
            extra = "\u001b[44;1m\u001b[37m"
        # Note: Nothing
        else:
            extra = "\u001b[0m"

        total = (extra,) + args + ("\u001b[0m",)

        # -----------------------------------------------------------------------------
        # Define action based on verbose
        # -----------------------------------------------------------------------------

        if verbose == 1:
            # Print
            if typeMsg in ["w"]:
                print(*total)

        elif verbose == 2:
            # Print
            if typeMsg in ["w", "q"]:
                print(*total)
            # Question result
            if typeMsg == "q":
                return query_yes_no("\t\t>> Do you want to continue?", extra=extra)

        elif verbose in [3,4]:
            # Print
            if typeMsg in ["w", "q", "i"]:
                print(*total)
            # Question result
            if typeMsg == "q":
                return query_yes_no("\t\t>> Do you want to continue?", extra=extra)

        elif verbose == 5:
            # Print
            print(*total)
            # Question result
            if typeMsg == "q":
                return query_yes_no("\t\t>> Do you want to continue?", extra=extra)

        return True # Default return value if no specific typeMsg is provided


if not sys.platform.startswith('win'):
    import termios
    import tty

class prompting_context:
    def __init__(self):
        # For Unix-based systems, save the terminal settings
        if not sys.platform.startswith('win'):
            self.old_settings = termios.tcgetattr(sys.stdin)

    def __enter__(self):
        # Set raw mode for Unix-based systems
        if not sys.platform.startswith('win'):
            tty.setraw(sys.stdin.fileno())
        return self

    def __exit__(self, *args):
        # Restore original terminal settings for Unix-based systems
        if not sys.platform.startswith('win'):
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def get_key(self, prompt="Press a key: "):
        # Use input() for Windows; it requires pressing Enter
        if sys.platform.startswith('win'):
            print(prompt, end='', flush=True)
            key = input()[0]  # Capture only the first character
        else:
            # For Unix-based systems, read a single character
            key = sys.stdin.read(1)
        return key

class InteractiveTerminalError(Exception):
    pass

def query_yes_no(question, extra=""):
    '''
    From https://stackoverflow.com/questions/3041986/apt-command-line-interface-like-yes-no-input 
    '''

    if not sys.stdin.isatty():
        raise InteractiveTerminalError("Interactive terminal response required - something is wrong with this run")

    # If stdout is currently redirected to a log file (e.g. per-beat MAESTRO logs), the question
    # would land in the log while stdin blocks forever on a prompt the user cannot see. Crash instead.
    # Note this does not trip under the Logger tee (--terminal mode), where prompts remain visible.
    if log_to_file._context_count > 0:
        raise InteractiveTerminalError("Interactive question asked while stdout is redirected to a log file - crashing instead of hanging on an invisible prompt")

    valid = {"y": True, "n": False, "e": None}
    prompt = " [y/n/e] (yes, no, exit)"

    while True:
        total = (extra,) + (question,) + (prompt,) + ("\u001b[0m",)
        printMsg(*total)
        with prompting_context() as context:
            choice = context.get_key()
        if len(choice) > 1:
            choice = choice[0]
        if choice in valid:
            printMsg(f"\t\t>> Received answer: {choice}")
            if valid[choice] is not None:
                printMsg(
                    f'\t\t>> Proceeding sending "{valid[choice]}" flag to main program'
                )
                return valid[choice]
            else:
                raise Exception("[MITIM] Exit request")
        else:
            printMsg("Please respond with 'y' (yes) or 'n' (no)\n")

# ---------------------------------------------------------------------------
# Thread-local stdout proxy — installed once, lets HiddenPrints work safely
# across multiple concurrent threads without the threads stomping on each
# other's sys.stdout replacement.
# ---------------------------------------------------------------------------

_hp_tls   = threading.local()   # per-thread: current HiddenPrints override
_hp_lock  = threading.Lock()    # guards the one-time proxy installation


class _ThreadLocalStdoutProxy:
    """sys.stdout replacement that dispatches writes to a per-thread override.

    If the calling thread has an active HiddenPrints context it sees its own
    filtered stream; all other threads see the original stdout unchanged.
    """

    def __init__(self, real):
        # Store without triggering __setattr__ overrides
        object.__setattr__(self, '_real', real)

    def write(self, msg):
        target = getattr(_hp_tls, 'override', None)
        (target if target is not None else self._real).write(msg)

    def flush(self):
        target = getattr(_hp_tls, 'override', None)
        (target if target is not None else self._real).flush()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_real'), name)


class HiddenPrints:
    """
    Usage:
            with IOtools.HiddenPrints():
                    printMsg("This will not be printed")

    Thread-safe: multiple threads can each be inside their own HiddenPrints
    context simultaneously without interfering with each other.
    """

    def __init__(self, show_if_contains=None):
        """Optionally show only lines that contain given string(s).

        Parameters
        ----------
        show_if_contains : str, iterable of str, or None, optional
            If a string, only lines whose text (after stripping leading
            whitespace) contains this string are printed. If an iterable
            of strings, a line is printed if it contains *any* of them.
            All other output is suppressed. If None (default), all output
            is suppressed (original behavior of HiddenPrints).
        """

        # Normalize to a list of substrings or None
        if show_if_contains is None:
            self._needles = None
        elif isinstance(show_if_contains, str):
            self._needles = [show_if_contains]
        else:
            # Assume iterable of strings
            self._needles = list(show_if_contains)

        # Tracks whether the *current line* should be shown. This is
        # needed because ``print`` may emit a single logical line via
        # multiple ``write`` calls (one per argument plus the newline).
        self._current_line_visible = False

    def __enter__(self):
        # Install the process-wide proxy once (thread-safe, idempotent)
        with _hp_lock:
            if not isinstance(sys.stdout, _ThreadLocalStdoutProxy):
                sys.stdout = _ThreadLocalStdoutProxy(sys.stdout)

        # Resolve the "real" stdout: skip through any enclosing HiddenPrints
        # so that visible lines always reach the actual terminal/file.
        prev = getattr(_hp_tls, 'override', None)
        self._original_stdout = prev._original_stdout if prev is not None \
            else sys.stdout._real  # type: ignore[attr-defined]
        self._devnull = open(os.devnull, "w")

        # Set this instance as the per-thread stdout override
        self._prev_override = prev
        _hp_tls.override = self

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore the previous per-thread override (None if outermost context)
        _hp_tls.override = self._prev_override
        if not self._devnull.closed:
            self._devnull.close()

    def write(self, message):
        """Conditionally write to stdout based on the configured prefix.

        If ``show_if_contains`` is None, everything is discarded
        (fully hidden). Otherwise, for each logical *line*, if any part of
        that line (after stripping leading whitespace) contains *any* of
        the configured substrings, the whole line is printed; otherwise
        the whole line is suppressed.
        """

        text = str(message)

        if self._needles is None:
            # Original behavior: hide everything inside the context
            self._devnull.write(text)
            return

        # ``print`` may call ``write`` multiple times for a single
        # logical line (one call per argument and one for the newline).
        # We therefore process the incoming text line-by-line and keep
        # state about whether the current line should be visible.
        for chunk in text.splitlines(keepends=True):
            # Decide visibility at the start of a (potentially new) line
            if not self._current_line_visible:
                stripped = chunk.lstrip()
                if any(needle in stripped for needle in self._needles):
                    self._current_line_visible = True

            # Route the chunk based on the current line's visibility
            if self._current_line_visible:
                self._original_stdout.write(chunk)
            else:
                self._devnull.write(chunk)

            # Reset visibility at end-of-line
            if chunk.endswith("\n"):
                self._current_line_visible = False

    def flush(self):
        # Ensure compatibility with file-like API expected for sys.stdout
        self._original_stdout.flush()
        self._devnull.flush()

'''
Log file utilities
--------------------------------
chatGPT 4o as of 08/18/2024
'''

@contextlib.contextmanager
def conditional_log_to_file(log_file=None, msg=None, write_log=True):

    if log_file is not None and write_log:
        with log_to_file(log_file, msg) as logger:
            yield logger
    else:
        if msg:
            print(msg)  # Optionally print the message even if not logging to file
        yield None  # Simply pass through without logging

def strip_ansi_codes(text):
    if not isinstance(text, (str, bytes)):
        text = str(text)  # Convert non-string types to string
    # Strip ANSI escape codes
    ansi_escape = re.compile(r"\x1B[@-_][0-?]*[ -/]*[@-~]")
    return ansi_escape.sub("", text)

class log_to_file:
    _context_count = 0  # Class attribute to keep track of context depth

    def __init__(self, log_file, msg=None):
        if msg is not None:
            print(msg)
        self.log_file = log_file
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        self.log = None
        self.saved_stdout_fd = None
        self.saved_stderr_fd = None

    def __enter__(self):
        if log_to_file._context_count == 0:
            # First entry into the context, set up logging.
            # Line-buffered (buffering=1) so progress streams to disk as each line is
            # printed, instead of only appearing when the ~8 KB block buffer fills or the
            # beat ends (__exit__ flushes) -- otherwise a long beat's run log looks empty.
            self.log = open(self.log_file, 'a', buffering=1)
            self.stdout_fd = sys.stdout.fileno()
            self.stderr_fd = sys.stderr.fileno()

            # Save the actual stdout (1) and stderr (2) file descriptors.
            self.saved_stdout_fd = os.dup(self.stdout_fd)
            self.saved_stderr_fd = os.dup(self.stderr_fd)

            # Redirect stdout and stderr to the log file.
            os.dup2(self.log.fileno(), self.stdout_fd)
            os.dup2(self.log.fileno(), self.stderr_fd)

            # Redirect Python's sys.stdout and sys.stderr to the log file.
            sys.stdout = self
            sys.stderr = self

            # Redirect warnings to the log file
            def logging_handler(message, category, filename, lineno, file=None, line=None):
                self.log.write(f"{category.__name__}: {strip_ansi_codes(message)}\n")
            warnings.showwarning = logging_handler

        log_to_file._context_count += 1  # Increment the context depth

        return self

    def write(self, message):
        # Remove ANSI codes from the message before writing to the log
        clean_message = strip_ansi_codes(message)
        try:
            self.log.write(clean_message)
        except ValueError:
            # If the file is closed, reopen it and try again (keep it line-buffered)
            self.log = open(self.log_file, 'a', buffering=1)
            self.log.write(clean_message)

    def flush(self):
        # Ensure sys.stdout and sys.stderr are flushed
        self.log.flush()

    def __exit__(self, exc_type, exc_value, traceback):
        log_to_file._context_count -= 1  # Decrement the context depth

        if log_to_file._context_count == 0:
            # Last exit from the context, restore the original state
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = self.stdout
            sys.stderr = self.stderr

            os.dup2(self.saved_stdout_fd, self.stdout_fd)
            os.dup2(self.saved_stderr_fd, self.stderr_fd)

            os.close(self.saved_stdout_fd)
            os.close(self.saved_stderr_fd)

            self.log.close()

            # Restore the original warnings behavior
            warnings.showwarning = warnings._showwarning_orig

        # If still inside a context, don't close the file or restore the state
    
    def close(self):
        """
        We provide this so that any code (like Python's logging)
        that attempts to close the stream doesn't blow up.
        """
        if self.log is not None and not self.log.closed:
            self.log.close()

class redirect_all_output_to_file:
    def __init__(self, logfile_path):
        self.logfile_path = logfile_path
        self.stdout_fd = None
        self.stderr_fd = None
        self.saved_stdout_fd = None
        self.saved_stderr_fd = None
        self.logfile = None

    def __enter__(self):
        # Save the actual stdout and stderr file descriptors.
        self.stdout_fd = sys.__stdout__.fileno()
        self.stderr_fd = sys.__stderr__.fileno()

        # Save a copy of the original file descriptors.
        self.saved_stdout_fd = os.dup(self.stdout_fd)
        self.saved_stderr_fd = os.dup(self.stderr_fd)

        # Open the log file.
        self.logfile = open(self.logfile_path, 'w')

        # Redirect stdout and stderr to the log file.
        os.dup2(self.logfile.fileno(), self.stdout_fd)
        os.dup2(self.logfile.fileno(), self.stderr_fd)

    def __exit__(self, exc_type, exc_value, traceback):
        # Restore stdout and stderr from the saved file descriptors.
        os.dup2(self.saved_stdout_fd, self.stdout_fd)
        os.dup2(self.saved_stderr_fd, self.stderr_fd)

        # Close the duplicated file descriptors.
        os.close(self.saved_stdout_fd)
        os.close(self.saved_stderr_fd)

        # Close the log file.
        if self.logfile:
            self.logfile.close()

def ignoreWarnings(module=None):
    if module is None:
        warnings.filterwarnings("ignore")
        logging.getLogger().setLevel(logging.CRITICAL)
    else:
        warnings.filterwarnings("ignore", module=module)  # "matplotlib\..*" )

'''
----------------------------------------------------------------------------------------
Logger
******
    This class is used to log the output of the program to a file. It is used in the
----------------------------------------------------------------------------------------
'''

class Logger(object):
    def __init__(self, logFile="logfile.log", append=False, writeAlsoTerminal=True):
        '''
        append=True (a resumed run) keeps what the file holds and writes a separator; otherwise it is started anew.
        The file is line-buffered, so it can be followed while the run goes (a fully buffered file stays empty
        for hours when the run prints little, e.g. while it waits on long transport evaluations).
        '''
        # Unwrap the thread-local proxy so Logger.terminal always points at the
        # real underlying stream.  Without this, Logger ↔ proxy ↔ HiddenPrints
        # ↔ Logger forms an infinite recursion cycle.
        raw = sys.stdout
        self.terminal = raw._real if isinstance(raw, _ThreadLocalStdoutProxy) else raw
        self.logFile = logFile
        self.writeAlsoTerminal = writeAlsoTerminal

        currentime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        print(f"- Creating log file: {logFile}")

        # Without --cold a first launch also asks to append: there is nothing to resume yet
        if append and os.path.exists(self.logFile) and os.path.getsize(self.logFile) > 0:
            self._log = open(self.logFile, "a", buffering=1)
            self._log.write(f"\n\n\t ~~~~~ Run resumed ({currentime}) ~~~~~ \n\n")
        else:
            self._log = open(self.logFile, "w", buffering=1)
            self._log.write(f"* New run ({currentime})\n")

    def write(self, message):
        if self.writeAlsoTerminal:
            self.terminal.write(message)
        self._log.write(strip_ansi_codes(message))

    def flush(self):
        self._log.flush()

    def close(self):
        self._log.flush()
        self._log.close()
