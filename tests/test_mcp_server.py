from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.mcp_server import LocalAIMCPServer


def test_mcp_server() -> None:
    print("=== Testing LocalAI MCP Server ===")
    server = LocalAIMCPServer(root_dir=ROOT_DIR)

    # 1. Test Tools List
    tools = server.list_tools()
    print(f"\n[1] Registered Tools count: {len(tools)}")
    for t in tools:
        print(f"  - {t['name']}: {t['description']}")
    assert len(tools) >= 8, f"Expected at least 8 tools, got {len(tools)}"

    # 2. Test JSON-RPC initialize
    init_req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    init_resp = server.handle_json_rpc(init_req)
    print(f"\n[2] Initialize Response: {json.dumps(init_resp, indent=2)}")
    assert init_resp["result"]["serverInfo"]["name"] == "localai-core-tools"

    # 3. Test Memory Tool Call
    mem_resp = server.call_tool("memory_get_profile", {})
    print(f"\n[3] memory_get_profile result: {mem_resp.get('status')} | summary: {mem_resp.get('summary')}")
    assert mem_resp["status"] == "success"

    # 4. Test RAG Search Tool Call
    rag_resp = server.call_tool("rag_search", {"query": "LocalAI architecture", "top_k": 2})
    print(f"\n[4] rag_search result: status={rag_resp.get('status')}, count={rag_resp.get('count', 0)}")
    assert "status" in rag_resp

    # 5. Test Grammar Tutor Tool Call
    grammar_resp = server.call_tool("tutor_grammar_check", {"text": "i has a question"})
    print(f"\n[5] tutor_grammar_check result: {grammar_resp}")
    assert grammar_resp["status"] == "success"

    # 6. Test JSON-RPC tools/call
    rpc_call_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "memory_get_profile",
            "arguments": {},
        },
    }
    rpc_call_resp = server.handle_json_rpc(rpc_call_req)
    print(f"\n[6] JSON-RPC tools/call Response content length: {len(rpc_call_resp['result']['content'][0]['text'])}")
    assert "result" in rpc_call_resp

    # 7. Test Resources List
    res_list = server.list_resources()
    print(f"\n[7] Registered Resources: {[r['uri'] for r in res_list]}")
    assert len(res_list) >= 2

    print("\n[OK] All MCP Server tests PASSED successfully!")


if __name__ == "__main__":
    test_mcp_server()
