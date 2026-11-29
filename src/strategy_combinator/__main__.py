"""Allow `python -m strategy_combinator` when src/ is on PYTHONPATH."""

from .cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
