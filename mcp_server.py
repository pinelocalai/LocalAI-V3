from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.mcp_server import LocalAIMCPServer


def main() -> None:
    server = LocalAIMCPServer(root_dir=ROOT_DIR)
    server.run_stdio_server()


if __name__ == "__main__":
    main()
