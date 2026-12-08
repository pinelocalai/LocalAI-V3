import json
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
from core.mcp_server import get_mcp_server


def test_agent_office_e2e():
    print("=== Testing Agent Office & Data Visualizer E2E ===")
    mcp = get_mcp_server(root_dir=ROOT_DIR)
    runner = AgentRunner(mcp_server=mcp, max_steps=4)

    # 1. Test Agent executing excel_modify fill_invoice
    tool_call_text = """```json
{
  "action": "excel_modify",
  "action_input": {
    "action": "fill_invoice",
    "file_path": "data/invoices/test_agent_invoice.xlsx",
    "customer_name": "Antigravity AI Labs",
    "customer_address": "888 Silicon Valley Blvd",
    "invoice_number": "INV-2026-9999",
    "invoice_date": "2026-08-20",
    "items": [
      {"description": "Autonomous Agent Tooling Suite", "quantity": 1, "unit_price": 38000.0},
      {"description": "Office & Word Automation Plugin", "quantity": 1, "unit_price": 12000.0}
    ]
  }
}
```"""
    action, args, thought = runner.parse_tool_call(tool_call_text)
    print(f"[1] Parsed action: {action}, args: {list(args.keys())}")
    assert action == "excel_modify"

    result = mcp.call_tool(action, args)
    print(f"    Invoice created at: {result.get('invoice_path')}")
    assert Path(result.get("invoice_path")).exists()

    # 2. Test Agent executing data_analyze_and_plot
    plot_call_text = """```json
{
  "action": "data_analyze_and_plot",
  "action_input": {
    "data_source": "data/test_workspace/monthly_sales.csv",
    "chart_type": "trend",
    "x_col": "Month",
    "y_col": "Revenue",
    "title": "2026 Revenue Trajectory"
  }
}
```"""
    action_p, args_p, _ = runner.parse_tool_call(plot_call_text)
    print(f"[2] Parsed action: {action_p}")
    assert action_p == "data_analyze_and_plot"

    result_p = mcp.call_tool(action_p, args_p)
    print(f"    Chart created at: {result_p.get('image_path')}")
    print(f"    Summary: {result_p.get('trend_direction')} | Growth: {result_p.get('growth_rate_pct')}%")
    assert Path(result_p.get("image_path")).exists()

    print("\n[OK] Agent E2E Office & Visualizer test PASSED successfully!")


if __name__ == "__main__":
    test_agent_office_e2e()
