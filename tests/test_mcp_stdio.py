"""Lance le vrai serveur MCP en sous-processus (transport stdio), comme le ferait Claude Desktop."""
import json
import os
import sys
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_stdio_server_subprocess(tmp_path):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "graphrag_defensif", "mcp", "--state", str(tmp_path / "s.json")],
        env={**os.environ, "PYTHONPATH": SRC})

    async def run():
        async with Client(params) as c:
            await c.call_tool("ingest_document", {"text": "Acme Robotics was founded in 1998.",
                                                  "source_id": "gov", "source_kind": "official"})
            r = await c.call_tool("ask", {"question": "When was Acme Robotics founded?"})
            return json.loads(r.content[0].text)

    ans = anyio.run(run)
    assert ans["value"] == "1998"
    assert (tmp_path / "s.json").exists()
