"""M0 smoke test: core dependencies import under Python 3.12."""

import sys


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_core_imports() -> None:
    import dateparser  # noqa: F401
    import langchain_anthropic  # noqa: F401
    import langgraph  # noqa: F401
    import pydantic  # noqa: F401
    import yaml  # noqa: F401
