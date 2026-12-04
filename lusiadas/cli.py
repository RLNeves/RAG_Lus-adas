"""What the command-line tools (lusiadas.index, lusiadas.evaluate) share."""

import sys
from collections.abc import Callable

from lusiadas.config import Config, load_config
from lusiadas.errors import user_message


def run_cli(command: Callable[[Config], None]) -> None:
    """Run command with the configuration; on failure print the reader's message
    (in Portuguese) and exit with code 1."""
    # The messages have accents; the Windows console's default encoding garbles them.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    config = load_config()
    try:
        command(config)
    except Exception as error:
        print(f"Erro: {user_message(error, config)}", file=sys.stderr)
        sys.exit(1)
