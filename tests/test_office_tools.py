import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from core.data_visualizer import DataVisualizer
from core.office_tools import CodeInspectorTool, ExcelTool, WordTool


def test_office_and_visualizer() -> None:
    print("=== Testing Office Tools and Data Visualizer ===")
    test_dir = ROOT_DIR / "data" / "test_workspace"
    test_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test Excel Invoice Autofill
    excel = ExcelTool(root_dir=ROOT_DIR)
    invoice_out = test_dir / "Test_Invoice.xlsx"
    inv_res = excel.fill_invoice(
        customer_name="TechCorp Global Ltd",
        customer_address="Building 8, Innovation Park, Shanghai",
        invoice_number="INV-2026-8888",
        invoice_date="2026-08-20",
        items=[
            {"description": "Enterprise Local AI Server Setup", "quantity": 2, "unit_price": 12000.0},
            {"description": "Custom LLM Persona & RAG Training", "quantity": 1, "unit_price": 25000.0},
            {"description": "Edge Voice ASR & XTTS Integration", "quantity": 1, "unit_price": 8500.0},
        ],
        output_path=str(invoice_out),
    )
    print(f"[1] Excel Invoice Created: {inv_res['invoice_path']}")
    assert invoice_out.exists(), "Invoice file was not created!"

    # 2. Test Excel Inspect
    inspect_res = excel.inspect(str(invoice_out))
    print(f"[2] Excel Inspect Success: Active sheet '{inspect_res['active_sheet']}', Total Rows: {inspect_res['total_rows']}")
    assert len(inspect_res["sheets"]) > 0

    # 3. Test Dataset Synthesis & Plotting
    sales_csv = test_dir / "monthly_sales.csv"
    sales_records = [
        {"Month": "2026-01", "Revenue": 45000, "Units": 120},
        {"Month": "2026-02", "Revenue": 52000, "Units": 140},
        {"Month": "2026-03", "Revenue": 61000, "Units": 165},
        {"Month": "2026-04", "Revenue": 58000, "Units": 155},
        {"Month": "2026-05", "Revenue": 74000, "Units": 190},
        {"Month": "2026-06", "Revenue": 89000, "Units": 230},
        {"Month": "2026-07", "Revenue": 105000, "Units": 270},
    ]
    excel.synthesize_dataset(output_path=str(sales_csv), records=sales_records)
    print(f"[3] Sales dataset created: {sales_csv}")

    # 4. Test Data Visualizer Plot
    visualizer = DataVisualizer(root_dir=ROOT_DIR)
    chart_out = test_dir / "sales_trend_chart.png"
    chart_res = visualizer.analyze_and_plot(
        data_source=str(sales_csv),
        chart_type="trend",
        x_col="Month",
        y_col="Revenue",
        title="2026 H1 Revenue Growth Trend",
        output_image_path=str(chart_out),
    )
    print(f"[4] Chart Plot Success: {chart_res['image_path']}")
    print(f"    Trend: {chart_res['trend_direction']} ({chart_res['growth_rate_pct']}%)")
    assert chart_out.exists(), "Chart image was not created!"

    # 5. Test Word Document Creation
    word = WordTool(root_dir=ROOT_DIR)
    word_out = test_dir / "Project_Report.docx"
    word_res = word.create_document(
        output_path=str(word_out),
        title="LocalAI V3 Enterprise Deployment Report",
        sections=[
            {
                "heading": "1. Executive Summary",
                "content": "LocalAI V3 successfully deployed local edge models with low latency and autonomous MCP agent capabilities.",
            },
            {
                "heading": "2. Sales & Growth Data",
                "content": "The following table details our H1 2026 revenue metrics:",
                "table": sales_records,
            },
        ],
    )
    print(f"[5] Word Document Created: {word_res['file']}")
    assert word_out.exists(), "Word document was not created!"

    # 6. Test Code Inspector
    code_tool = CodeInspectorTool(root_dir=ROOT_DIR)
    code_res = code_tool.inspect_code(str(ROOT_DIR / "core" / "office_tools.py"), start_line=1, max_lines=30)
    print(f"[6] Code Inspector Success: Syntax '{code_res['syntax_status']}', Lines: {code_res['showing_lines']}")
    assert code_res["syntax_status"] == "valid"

    print("\n[OK] All Office, Data Visualizer, and Code Inspector tests PASSED successfully!")


if __name__ == "__main__":
    test_office_and_visualizer()
