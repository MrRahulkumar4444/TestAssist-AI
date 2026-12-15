# Python Package Management with pip

## Installing Python Packages Using pip

`pip` is the standard package installer for Python. To install a package from PyPI, run:

```bash
python -m pip install requests
```

Using `python -m pip` instead of bare `pip` is strongly recommended because it guarantees that the package is installed into the exact Python interpreter and virtual environment you are running.

### Installing Specific Versions and Requirements Files

- Install a specific version:
  ```bash
  python -m pip install fastapi==0.115.0
  ```
- Install multiple dependencies from a `requirements.txt` file:
  ```bash
  python -m pip install -r requirements.txt
  ```
- Upgrade an already installed package:
  ```bash
  python -m pip install --upgrade numpy
  ```
- Export currently installed packages to `requirements.txt`:
  ```bash
  python -m pip freeze > requirements.txt
  ```

## Troubleshooting Common pip Installation Errors

### pip is not recognized or PATH Issues
If your terminal says `'pip' is not recognized as an internal or external command`, Python's `Scripts` directory is not on your system `PATH`.
Solution:
1. Run `python -m pip install <package>` instead of `pip install <package>`.
2. On Windows, you can also run `py -m pip install <package>`.

### PermissionError During Installation
If you see `PermissionError: [WinError 5] Access is denied` or `Permission denied` on Linux/macOS:
- Avoid using `sudo pip install` globally.
- Activate a virtual environment (`venv`) first, or pass `--user`:
  ```bash
  python -m pip install --user pandas
  ```

### SSL: CERTIFICATE_VERIFY_FAILED or Proxy Errors
Corporate networks or outdated root certificates can cause SSL verification failures:
1. Upgrade `certifi` and `pip` if possible.
2. Verify whether an HTTPS proxy (`HTTP_PROXY`, `HTTPS_PROXY`) is required.
3. Point pip to an internal certificate bundle with `--cert path/to/ca-bundle.crt`.

### Failed Building Wheel for Native Extensions
When installing packages with C/Rust extensions (e.g., `numpy`, `chromadb`, `pydantic-core`), a missing C++ compiler or incompatible Python version can cause `error: Microsoft Visual C++ 14.0 or greater is required`.
Solution:
1. Upgrade `pip`, `setuptools`, and `wheel`: `python -m pip install --upgrade pip setuptools wheel`.
2. Ensure you are using a supported Python version where prebuilt binary wheels exist on PyPI.
