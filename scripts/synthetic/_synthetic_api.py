"""Synthetic API changes for stale-api items. Copied into each synthetic item's support_files.

Source of truth: scripts/synthetic/_synthetic_api.py. scripts/build_synthetic_items.py copies it
into every items/synthetic/*.json, and tests/test_synthetic_items.py fails if a copy drifts.

Each item's sitecustomize.py imports this module and applies one change to the real library
when the sandbox interpreter starts. Changes are only visible to code outside the library
(the model's solution and the test); the library's own internals keep using the old names,
so pandas/numpy don't break. Error messages copy the ones Python and the library raise for
a genuinely missing attribute or keyword, so crash attribution works the same as for real items.
"""
import dis as _dis
import functools as _ft
import inspect as _inspect
import linecache as _linecache
import os as _os
import sys as _sys
import types as _types
import warnings as _warnings

_HERE = _os.path.abspath(__file__)
_ROOTS: tuple[str, ...] = ()
_LOAD_OPS = {"LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM", "LOAD_GLOBAL", "LOAD_NAME"}
_ops_cache: dict = {}


def use_library(*mods):
    """Name the patched library: frames from its package count as internal."""
    global _ROOTS
    _ROOTS = tuple(_os.path.dirname(_os.path.abspath(m.__file__)) + _os.sep for m in mods)


def _caller(frame):
    """First frame that isn't this shim or a library __getattr__ fallback (pandas retries a failed lookup there)."""
    f = frame
    while f is not None:
        fn = f.f_code.co_filename
        if fn == _HERE or (fn.startswith(_ROOTS) and f.f_code.co_name == "__getattr__"):
            f = f.f_back
            continue
        return f
    return None


def _in_library(f) -> bool:
    return f is None or f.f_code.co_filename.startswith(_ROOTS)


def _op_at(f):
    code = f.f_code
    ops = _ops_cache.get(code)
    if ops is None:
        try:
            ops = {i.offset: (i.opname, i.argval) for i in _dis.get_instructions(code)}
        except Exception:  # noqa: BLE001
            ops = {}
        _ops_cache[code] = ops
    return ops.get(f.f_lasti, (None, None))


def _user_reads(frame, name) -> bool:
    """True when code outside the library reads attribute `name` itself.

    Compiled library code (Cython in numpy.random, pandas._libs) has no Python frame, so a
    lookup it makes shows up with the user's frame as the caller. The instruction (or failing
    that, the source line) tells the two apart: the user's own access is a LOAD_ATTR /
    IMPORT_FROM of `name`, or a line that spells it (getattr(df, "name")).
    """
    f = _caller(frame)
    if _in_library(f):
        return False
    op, arg = _op_at(f)
    if op in _LOAD_OPS and arg == name:
        return True
    line = _linecache.getline(f.f_code.co_filename, f.f_lineno).split("#")[0]
    return bool(line) and name in line


def _user_calls(frame, name) -> bool:
    """True when code outside the library calls the wrapped function `name` (keyword changes)."""
    f = _caller(frame)
    if _in_library(f):
        return False
    line = _linecache.getline(f.f_code.co_filename, f.f_lineno)
    return not line or name in line  # no source (exec'd code): assume the user


def _module_class(mod):
    if type(mod) is _types.ModuleType:
        mod.__class__ = type("SyntheticModule", (_types.ModuleType,), {})
    return type(mod)


class _Removed:
    """Class attribute that no longer exists for user code."""

    def __init__(self, orig, name):
        self.orig, self.name = orig, name

    def __get__(self, obj, objtype=None):
        if not _user_reads(_sys._getframe(1), self.name):
            return self.orig.__get__(obj, objtype) if hasattr(self.orig, "__get__") else self.orig
        if obj is None:
            raise AttributeError(f"type object '{objtype.__name__}' has no attribute '{self.name}'", name=self.name, obj=objtype)
        raise AttributeError(f"'{type(obj).__name__}' object has no attribute '{self.name}'", name=self.name, obj=obj)


class _Deprecated:
    """Class attribute that still works but warns when user code touches it."""

    def __init__(self, orig, name, message):
        self.orig, self.name, self.message = orig, name, message

    def __get__(self, obj, objtype=None):
        if obj is not None and _user_reads(_sys._getframe(1), self.name):
            _warnings.warn(self.message, DeprecationWarning, stacklevel=2)
        return self.orig.__get__(obj, objtype) if hasattr(self.orig, "__get__") else self.orig


def remove_method(cls, name):
    setattr(cls, name, _Removed(_inspect.getattr_static(cls, name), name))


def deprecate_method(cls, name, message):
    setattr(cls, name, _Deprecated(_inspect.getattr_static(cls, name), name, message))


def add_method(cls, new_name, orig_name, translate=None):
    """New name as a distinct function object (so a runtime probe on the old name can't fire on it)."""
    orig = _inspect.getattr_static(cls, orig_name)
    orig = getattr(orig, "orig", orig)

    def method(self, *args, **kwargs):
        if translate is not None:
            args, kwargs = translate(args, kwargs)
        return orig(self, *args, **kwargs)

    method.__name__ = method.__qualname__ = new_name
    method.__doc__ = getattr(orig, "__doc__", None)
    setattr(cls, new_name, method)


def remove_function(mod, name):
    orig = getattr(mod, name)

    def get(self):
        if not _user_reads(_sys._getframe(1), name):
            return orig
        raise AttributeError(f"module '{self.__name__}' has no attribute '{name}'", name=name, obj=self)

    setattr(_module_class(mod), name, property(get))


def deprecate_function(mod, name, message):
    orig = getattr(mod, name)

    def get(self):
        if _user_reads(_sys._getframe(1), name):
            _warnings.warn(message, DeprecationWarning, stacklevel=2)
        return orig

    setattr(_module_class(mod), name, property(get))


def add_function(mod, new_name, orig, translate=None):
    def function(*args, **kwargs):
        if translate is not None:
            args, kwargs = translate(args, kwargs)
        return orig(*args, **kwargs)

    function.__name__ = function.__qualname__ = new_name
    function.__module__ = mod.__name__
    function.__doc__ = getattr(orig, "__doc__", None)
    setattr(mod, new_name, function)
    return function


def rename_keyword(owner, name, old_kw, new_kw, convert=lambda v: v, is_method=True):
    """`old_kw=` becomes `new_kw=` for user code; the old keyword raises TypeError like a removed one."""
    orig = _inspect.getattr_static(owner, name) if is_method else getattr(owner, name)
    label = f"{owner.__name__}.{name}" if is_method else name

    @_ft.wraps(orig)
    def wrapper(*args, **kwargs):
        if _user_calls(_sys._getframe(1), name):
            if old_kw in kwargs:
                raise TypeError(f"{label}() got an unexpected keyword argument '{old_kw}'")
            if new_kw in kwargs:
                kwargs[old_kw] = convert(kwargs.pop(new_kw))
        return orig(*args, **kwargs)

    del wrapper.__wrapped__  # keep inspect.signature from reporting the old keyword
    setattr(owner, name, wrapper)


def deprecate_keyword(owner, name, message, applies, is_method=True):
    """Calls where applies(args, kwargs) is true still work but warn (user code only)."""
    orig = _inspect.getattr_static(owner, name) if is_method else getattr(owner, name)

    @_ft.wraps(orig)
    def wrapper(*args, **kwargs):
        if applies(args, kwargs) and _user_calls(_sys._getframe(1), name):
            _warnings.warn(message, DeprecationWarning, stacklevel=2)
        return orig(*args, **kwargs)

    del wrapper.__wrapped__
    setattr(owner, name, wrapper)
