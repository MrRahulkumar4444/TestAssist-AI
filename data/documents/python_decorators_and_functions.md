# Python Decorators Reference and Examples

## What Is a Python Decorator?

A Python decorator is a callable (typically a function) that takes another function or class as an argument, wraps or extends its behavior without permanently modifying its source code, and returns a new callable.

Decorators rely on Python's first-class functions and closures. The `@decorator_name` syntax is syntactic sugar for `func = decorator_name(func)`.

## Writing a Basic Decorator with functools.wraps

Always use `@functools.wraps(func)` on the inner `wrapper` function so that the original function's `__name__`, `__doc__`, and type metadata are preserved.

```python
import functools
import time


def log_execution_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"{func.__name__} executed in {elapsed:.2f} ms")
        return result

    return wrapper


@log_execution_time
def compute_sum(n: int) -> int:
    """Return sum of integers from 0 to n - 1."""
    return sum(range(n))


print(compute_sum(100000))
print(compute_sum.__name__)  # Prints 'compute_sum' thanks to functools.wraps
```

## Parameterized Decorators

To accept arguments in a decorator (such as `@retry(max_attempts=3)`), create an outer factory function that returns the actual decorator:

```python
import functools


def retry(max_attempts: int = 3):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    print(f"Attempt {attempt} failed: {exc}")
            raise last_exc

        return wrapper

    return decorator
```

## Common Decorator Pitfalls

1. **Forgetting `return func(*args, **kwargs)` inside `wrapper`:** Causes the decorated function to always return `None`.
2. **Omitting `*args, **kwargs`:** Prevents the decorator from working on functions with arguments.
3. **Omitting `@functools.wraps(func)`:** Breaks introspection, documentation generators, and frameworks like FastAPI or Pytest.
