import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from core.agent_runner import AgentRunner
from core.chat_router import ChatRouter
from core.mcp_server import get_mcp_server
from core.office_tools import ExcelTool


def test_smart_fill_and_agent_scenario():
    print("=== Testing User Scenario: '往里面填充信息，黄小天 16岁' ===")

    # 1. Test Excel parse_natural_data
    excel = ExcelTool(root_dir=ROOT_DIR)
    parsed = excel.parse_natural_data("往里面填充信息，黄小天 16岁")
    print(f"[1] Parsed entities: {parsed}")
    assert parsed.get("姓名") == "黄小天"
    assert parsed.get("年龄") == "16岁"

    # 2. Test Smart Fill on a blank Excel file
    test_excel = ROOT_DIR / "data" / "test_workspace" / "新建 Microsoft Excel 工作表.xlsx"
    if test_excel.exists():
        test_excel.unlink()

    res = excel.smart_fill(file_path=str(test_excel), text_or_data="黄小天 16岁")
    print(f"[2] Smart Fill Result: {res['status']} | Appended count: {res['appended_count']}")
    assert test_excel.exists()

    # Inspect to verify columns and data
    inspect_res = excel.inspect(str(test_excel))
    print(f"    Inspect table:\n{inspect_res['markdown_preview']}")
    assert inspect_res["total_rows"] >= 1

    # 3. Test ChatRouter on attached file query
    router = ChatRouter()
    query = f"[Attached File: {test_excel.resolve()}]\n往里面填充信息，黄小天 16岁"
    decision = router.route(query)
    print(f"[3] Router Decision: {decision.mode} (Reason: {decision.reason})")
    assert decision.mode == "agent"

    # 4. Test AgentRunner execution with simulated model refusal (forcing autonomous smart fill)
    mcp = get_mcp_server(root_dir=ROOT_DIR)
    runner = AgentRunner(mcp_server=mcp)

    def dummy_llm_asking_cells(prompt: str) -> str:
        # Simulates the model returning "I need to know which cells you want me to fill..."
        return "I need to know which cells you want me to fill with that information."

    agent_resp = runner.run_agent_loop(
        user_query=query,
        system_prompt=runner.build_tool_system_prompt(),
        llm_generate_fn=dummy_llm_asking_cells,
    )
    print(f"[4] Agent Final Output:\n{agent_resp}")
    assert "已成功为您在 Excel 表格中填入信息" in agent_resp

    print("\n[OK] Smart fill and Agent autonomous proactive fallback PASSED successfully!")


if __name__ == "__main__":
    test_smart_fill_and_agent_scenario()
