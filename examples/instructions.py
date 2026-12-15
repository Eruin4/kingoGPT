"""Run the word-order example with its bundled JSON rules."""

from pathlib import Path

from kingogpt.session_cli import main


if __name__ == '__main__':
    main(default_rules=Path(__file__).with_suffix('.json'))
