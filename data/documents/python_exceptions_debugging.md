# Common Python Exceptions and Debugging Guide

## ModuleNotFoundError and ImportError

`ModuleNotFoundError: No module named 'xyz'` is raised when Python cannot locate the requested module or package in `sys.path`.

### Common Causes of ModuleNotFoundError
1. **Package is not installed:** You have not run `python -m pip install <package>`.
2. **Wrong Python interpreter or virtual environment:** The package was installed globally or in another environment, while your script or IDE is executing a different `python` binary.
3. **Misspelled module name:** Import names sometimes differ from PyPI package names (for example, `pip install PyMuPDF` is imported as `import fitz`, and `pip install python-docx` is imported as `import docx`).
4. **Missing `__init__.py` or wrong working directory:** Local relative imports fail when running a file directly from inside a subpackage instead of using `python -m package.module` from the project root.
5. **Shadowing filenames:** Naming your script `requests.py` or `json.py` causes Python to import your local file instead of the standard library or third-party package.

### How to Fix ModuleNotFoundError
1. Check which Python executable is active:
   ```python
   import sys
   print(sys.executable)
   print(sys.path)
   ```
2. Install the package using that exact interpreter:
   ```bash
   python -m pip install <package_name>
   ```
3. Run project modules from the repository root with `-m`:
   ```bash
   python -m app.main
   ```

## IndexError: list index out of range

`IndexError` occurs when you attempt to access a sequence (such as a `list`, `tuple`, or `str`) using an integer index that is outside its valid bounds (`0` to `len(seq) - 1`, or `-len(seq)` to `-1`).

### Common Causes of IndexError
1. **Off-by-one loop bounds:** Using `range(len(items) + 1)` or `while i <= len(items):` attempts to read `items[len(items)]`, which does not exist.
2. **Accessing elements of an empty list:** Calling `results[0]` when a query or split returned `[]`.
3. **Mutating a list while iterating over its indices:** Removing items shrinks `len(items)` mid-loop.

### Example and Fix for IndexError
Broken code:
```python
items = ["alpha", "beta"]
for i in range(len(items) + 1):  # Raises IndexError when i == 2
    print(items[i])
```
Fixed code:
```python
items = ["alpha", "beta"]
for item in items:
    print(item)

# Safe indexing on potentially empty sequences:
first = items[0] if items else None
```

## KeyError and TypeError

### KeyError
`KeyError` occurs when accessing a missing key in a Python `dict` using `d["missing_key"]`.
Use `d.get("missing_key", default_value)` or check `if "key" in d:` before indexing.

### TypeError
`TypeError` is raised when an operation or function is applied to an object of an inappropriate type, such as `"age: " + 25`, calling a non-callable object (`x()` when `x` is an `int` or `None`), or passing the wrong number of arguments to a function.
