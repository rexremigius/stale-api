json.dumps(obj, *, indent=None, sort_keys=False, default=None, ensure_ascii=True) -> str
    Serialize obj to a JSON formatted string. indent pretty-prints nested
    structures; sort_keys orders dictionary keys.

    >>> json.dumps({"b": 1, "a": [1, 2]}, sort_keys=True)
    '{"a": [1, 2], "b": 1}'

json.loads(s, *, object_hook=None, parse_float=None, parse_int=None) -> Any
    Deserialize s (a str, bytes or bytearray holding a JSON document) to a Python object.

    >>> json.loads('{"ok": true, "n": null}')
    {'ok': True, 'n': None}

pathlib.Path.read_text(encoding=None, errors=None, newline=None) -> str
    Return the decoded contents of the file as a string.

    >>> p = Path("notes.txt"); p.write_text("hello\n")
    6
    >>> p.read_text()
    'hello\n'

pathlib.Path.glob(pattern, *, case_sensitive=None, recurse_symlinks=False)
    Iterate over this subtree and yield all existing files and directories
    matching the relative pattern. "**" matches any number of directories.

    >>> sorted(Path("src").glob("**/*.py"))
    [PosixPath('src/app/__init__.py'), PosixPath('src/app/main.py')]

functools.lru_cache(maxsize=128, typed=False)
    Decorator that wraps a function with a memoizing callable that saves up to
    the maxsize most recent calls. Arguments must be hashable.

    >>> @lru_cache(maxsize=None)
    ... def fib(n):
    ...     return n if n < 2 else fib(n - 1) + fib(n - 2)
    >>> fib(30)
    832040

datetime.datetime.strptime(date_string, format) -> datetime
    Return a datetime parsed from date_string according to format.

    >>> datetime.strptime("2021-03-04 05:06", "%Y-%m-%d %H:%M")
    datetime.datetime(2021, 3, 4, 5, 6)

datetime.datetime.isoformat(sep='T', timespec='auto') -> str
    Return a string representing the date and time in ISO 8601 format.

    >>> datetime(2021, 3, 4, 5, 6).isoformat()
    '2021-03-04T05:06:00'

re.sub(pattern, repl, string, count=0, flags=0) -> str
    Return the string obtained by replacing the leftmost non-overlapping
    occurrences of pattern in string by the replacement repl.

    >>> re.sub(r"\s+", " ", "a   b\tc")
    'a b c'

re.fullmatch(pattern, string, flags=0) -> Match | None
    If the whole string matches the regular expression pattern, return a
    corresponding Match. Return None otherwise.

    >>> bool(re.fullmatch(r"[A-Z]{3}-\d{4}", "ABC-1234"))
    True

textwrap.dedent(text) -> str
    Remove any common leading whitespace from every line in text.

    >>> textwrap.dedent("    a\n      b\n")
    'a\n  b\n'

shutil.copyfile(src, dst, *, follow_symlinks=True) -> str
    Copy the contents (no metadata) of the file named src to a file named dst
    and return dst. dst must be the complete target file name.

os.environ.get(key, default=None) -> str | None
    Return the value of the environment variable key if it exists, or default.

    >>> os.environ.get("NO_SUCH_VARIABLE", "fallback")
    'fallback'

subprocess.run(args, *, capture_output=False, text=None, check=False, timeout=None, cwd=None, env=None)
    Run the command described by args, wait for it to complete, then return a
    CompletedProcess instance. With check=True a non-zero exit code raises
    CalledProcessError.

    >>> subprocess.run(["echo", "hi"], capture_output=True, text=True).stdout
    'hi\n'

logging.basicConfig(*, level=None, format=None, filename=None, force=False)
    Do basic configuration for the logging system by creating a StreamHandler
    with a default Formatter and adding it to the root logger.

    >>> logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

argparse.ArgumentParser.add_argument(name or flags..., *, action, nargs, default, type, choices, required, help)
    Define how a single command-line argument should be parsed.

    >>> parser = argparse.ArgumentParser(prog="tool")
    >>> _ = parser.add_argument("--retries", type=int, default=3)
    >>> parser.parse_args(["--retries", "5"]).retries
    5

uuid.uuid4() -> UUID
    Generate a random UUID.

    >>> len(str(uuid.uuid4()))
    36

hashlib.sha256(data=b'', *, usedforsecurity=True)
    Return a SHA-256 hash object; call update() with bytes, then hexdigest().

    >>> hashlib.sha256(b"abc").hexdigest()[:16]
    'ba7816bf8f01cfea'

time.perf_counter() -> float
    Return the value (in fractional seconds) of a performance counter. Only the
    difference between the results of two calls is meaningful.

contextlib.suppress(*exceptions)
    Return a context manager that suppresses any of the specified exceptions
    if they occur in the body of a with statement.

    >>> with suppress(FileNotFoundError):
    ...     os.remove("missing.tmp")

urllib.parse.urlparse(urlstring, scheme='', allow_fragments=True) -> ParseResult
    Split a URL into its parts: scheme, network location, path, parameters and fragment.

    >>> urlparse("https://example.org/a/b?x=1").netloc
    'example.org'

string.Template(template).substitute(mapping=None, /, **kwds) -> str
    Perform $-based substitutions, returning a new string.

    >>> Template("$who likes $what").substitute(who="tim", what="pie")
    'tim likes pie'

enum.Enum
    Base class for creating enumerated constants.

    >>> class Color(Enum):
    ...     RED = 1
    ...     GREEN = 2
    >>> Color(2).name
    'GREEN'
