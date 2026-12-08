import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.agent_runner import AgentRunner
from core.mcp_server import LocalAIMCPServer

mcp = LocalAIMCPServer(root_dir=Path("."))
agent = AgentRunner(mcp_server=mcp, max_steps=3)

test_cases = [
    ("doc", "inspect this word document", ".docx"),
    ("spreadsheet", "analyze my excel file", ".xlsx"),
    ("pdf", "read the attached pdf", ".pdf"),
    ("code", "review python code", ".py"),
    ("search", "search the web for AI news", None),
    ("complex", "what do you think about life", None),
]

for qtype, query, ext in test_cases:
    task = agent._detect_task_type(query, ext)
    allowed = agent._TOOL_GROUPS.get(task)
    steps = agent._TASK_MAX_STEPS.get(task, 3)
    num_tools = len(allowed) if allowed else "ALL"
    print(f"{qtype}: task={task}, tools={num_tools}, max_steps={steps}")

# Test that build_tool_system_prompt reduces tool count
prompt_doc = agent.build_tool_system_prompt("", user_query="read the docx file", attached_ext=".docx")
prompt_all = agent.build_tool_system_prompt("", user_query="what is the weather")
doc_count = prompt_doc.count("**")
all_count = prompt_all.count("**")
print(f"\nDoc subset prompt tool mentions: {doc_count}")
print(f"Complex (all) prompt tool mentions: {all_count}")
assert doc_count < all_count, "Subset should have fewer tools than full set"

print("\nTool subset injection PASSED!")
