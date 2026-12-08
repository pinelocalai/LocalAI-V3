from __future__ import annotations

import json
import re
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.data_visualizer import DataVisualizer
from core.memory_store import MemoryStore
from core.office_tools import CodeInspectorTool, ExcelTool, PDFTool, WordTool
from core.rag_store import RAGStore
from core.web_knowledge import WebKnowledgeIngestor


@dataclass
class MCPToolDefinition:
    name: str
    description: str
    inputSchema: dict[str, Any]
    handler: Callable[..., Any] = field(repr=False)


class LocalAIMCPServer:
    """
    Standard Model Context Protocol (MCP) Server for LocalAI_V3.

    Provides:
    1. Direct in-process tool dispatching for internal Agent runner.
    2. Standard JSON-RPC 2.0 stdio transport for external MCP clients
       (e.g., Cursor, Claude Desktop, Antigravity, Open WebUI).
    """

    PROTOCOL_VERSION = "2024-11-05"
    SERVER_NAME = "localai-core-tools"
    SERVER_VERSION = "1.0.0"

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR
        self.rag = RAGStore(root_dir=self.root_dir)
        self.memory = MemoryStore(root_dir=self.root_dir)
        self.web = WebKnowledgeIngestor(root_dir=self.root_dir)
        self.excel = ExcelTool(root_dir=self.root_dir)
        self.word = WordTool(root_dir=self.root_dir)
        self.code_inspector = CodeInspectorTool(root_dir=self.root_dir)
        self.visualizer = DataVisualizer(root_dir=self.root_dir)
        self.pdf = PDFTool(root_dir=self.root_dir)

        self._tools: dict[str, MCPToolDefinition] = {}
        self._register_default_tools()


    def _register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[..., Any],
    ) -> None:
        self._tools[name] = MCPToolDefinition(
            name=name,
            description=description,
            inputSchema=input_schema,
            handler=handler,
        )

    def _register_default_tools(self) -> None:
        # 1. RAG Search
        self._register_tool(
            name="rag_search",
            description="Search local knowledge base for relevant notes, documents, and learning materials.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query or question to retrieve knowledge for.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top relevant chunks to retrieve (default: 3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
            handler=self._tool_rag_search,
        )

        # 2. RAG Ingest Text
        self._register_tool(
            name="rag_ingest_text",
            description="Save a new text note, study summary, or snippet directly into the local RAG knowledge base.",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title or filename for the new document (e.g. 'python_tips.md').",
                    },
                    "content": {
                        "type": "string",
                        "description": "The text content or markdown to save.",
                    },
                },
                "required": ["title", "content"],
            },
            handler=self._tool_rag_ingest_text,
        )

        # 3. RAG Rebuild Index
        self._register_tool(
            name="rag_rebuild_index",
            description="Rebuild the vector/TF-IDF search index from all local documents in data/knowledge.",
            input_schema={
                "type": "object",
                "properties": {},
            },
            handler=self._tool_rag_rebuild_index,
        )

        # 4. Web Search
        self._register_tool(
            name="web_search",
            description="Search the live internet using Bing/DuckDuckGo for up-to-date information, documentation, or tutorials.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords or search phrase.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of search results to return (default: 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
            handler=self._tool_web_search,
        )

        # 5. Web Crawl and Ingest
        self._register_tool(
            name="web_crawl_and_ingest",
            description="Crawl a webpage from a URL, extract readable text, and save it directly into local RAG knowledge base.",
            input_schema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The HTTP/HTTPS URL of the webpage to crawl.",
                    },
                },
                "required": ["url"],
            },
            handler=self._tool_web_crawl_and_ingest,
        )

        # 6. Memory Get Profile
        self._register_tool(
            name="memory_get_profile",
            description="Retrieve user learning preferences, project profile, and long-term stable facts.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional search term to filter specific memories.",
                        "default": "",
                    },
                },
            },
            handler=self._tool_memory_get_profile,
        )

        # 7. Memory Add Fact
        self._register_tool(
            name="memory_add_fact",
            description="Store a permanent fact, preference, or learning habit about the user into local memory.",
            input_schema={
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The statement or preference to remember (e.g., 'User is preparing for IELTS speaking exam.').",
                    },
                },
                "required": ["fact"],
            },
            handler=self._tool_memory_add_fact,
        )

        # 8. English Grammar / Tutor Check
        self._register_tool(
            name="tutor_grammar_check",
            description="Analyze an English sentence or paragraph for grammatical errors, vocabulary improvements, and natural tone.",
            input_schema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The English text to inspect and improve.",
                    },
                },
                "required": ["text"],
            },
            handler=self._tool_tutor_grammar_check,
        )

        # 9. Vision Analyze Image
        self._register_tool(
            name="vision_analyze_image",
            description="Analyze a local image or screenshot using Qwen-VL multimodal model.",
            input_schema={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Absolute or relative path to the image file.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The question or instruction about the image.",
                        "default": "Describe what you see in this image in detail.",
                    },
                },
                "required": ["image_path"],
            },
            handler=self._tool_vision_analyze_image,
        )

        # 10. Excel / CSV Inspect
        self._register_tool(
            name="excel_inspect",
            description="Inspect the structure, sheet names, headers, row count, and sample data of a local Excel (.xlsx) or CSV file.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the local Excel (.xlsx) or CSV (.csv) file.",
                    },
                    "sheet_name": {
                        "type": "string",
                        "description": "Optional sheet name to inspect (default: first sheet).",
                    },
                    "max_rows": {
                        "type": "integer",
                        "description": "Maximum number of rows to preview (default: 15).",
                        "default": 15,
                    },
                },
                "required": ["file_path"],
            },
            handler=self._tool_excel_inspect,
        )

        # 11. Excel Modify & Invoice Auto-fill
        self._register_tool(
            name="excel_modify",
            description="Modify an Excel sheet: write a specific cell, append rows, or auto-fill a complete customer invoice/bill with items.",
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["write_cell", "append_rows", "fill_invoice"],
                        "description": "Action type: 'write_cell', 'append_rows', or 'fill_invoice'.",
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Target Excel file path (or template path if fill_invoice).",
                    },
                    "cell": {
                        "type": "string",
                        "description": "Cell coordinate (e.g. 'A1', 'B5', 'D12') when action is write_cell.",
                    },
                    "value": {
                        "description": "The value or formula to write when action is write_cell.",
                    },
                    "rows": {
                        "type": "array",
                        "description": "List of rows (dict or list) when action is append_rows.",
                    },
                    "customer_name": {
                        "type": "string",
                        "description": "Customer/client name when action is fill_invoice.",
                    },
                    "customer_address": {
                        "type": "string",
                        "description": "Customer address when action is fill_invoice.",
                    },
                    "invoice_number": {
                        "type": "string",
                        "description": "Invoice number when action is fill_invoice.",
                    },
                    "invoice_date": {
                        "type": "string",
                        "description": "Invoice date when action is fill_invoice.",
                    },
                    "items": {
                        "type": "array",
                        "description": "List of line items [{'description': '...', 'quantity': 1, 'unit_price': 100.0}] when action is fill_invoice.",
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional destination path to save modified file.",
                    },
                },
                "required": ["action", "file_path"],
            },
            handler=self._tool_excel_modify,
        )

        # 12. Excel Synthesize Data
        self._register_tool(
            name="excel_synthesize_data",
            description="Create or synthesize a brand-new structured Excel or CSV dataset with specified columns and records.",
            input_schema={
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Destination file path (.xlsx or .csv).",
                    },
                    "records": {
                        "type": "array",
                        "description": "List of dictionary records to write into the dataset.",
                    },
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional ordered list of column names.",
                    },
                },
                "required": ["output_path", "records"],
            },
            handler=self._tool_excel_synthesize_data,
        )

        # 13. Word Document Operate
        self._register_tool(
            name="word_operate",
            description="Inspect Word documents (.docx), fill Word template placeholders (e.g. {{CUSTOMER_NAME}}, {{ADDRESS}}), or generate new Word reports.",
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["inspect", "fill_template", "create_document"],
                        "description": "Action type: 'inspect', 'fill_template', or 'create_document'.",
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Source Word file path (or template path).",
                    },
                    "replacements": {
                        "type": "object",
                        "description": "Dict of placeholder replacements (e.g. {'CUSTOMER_NAME': 'John Doe', 'ADDRESS': '123 Tech Ave'}) when action is fill_template.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Document title when action is create_document.",
                    },
                    "sections": {
                        "type": "array",
                        "description": "List of sections [{'heading': '...', 'content': '...', 'table': [...]}] when action is create_document.",
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional output path to save the resulting .docx file.",
                    },
                },
                "required": ["action", "file_path"],
            },
            handler=self._tool_word_operate,
        )

        # 14. Code Inspector
        self._register_tool(
            name="code_inspect",
            description="Read, inspect, and syntax-check local source code files (.py, .js, .ts, .json, .cpp, .html, .sql, etc.).",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to local code file.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Start line number (default: 1).",
                        "default": 1,
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "Max lines to return (default: 120).",
                        "default": 120,
                    },
                },
                "required": ["file_path"],
            },
            handler=self._tool_code_inspect,
        )

        # 15. Data Analyze and Plot Trend
        self._register_tool(
            name="data_analyze_and_plot",
            description="Analyze numerical/statistical trends from an Excel or CSV file and plot a high-resolution visualization chart (line, bar, scatter, pie, histogram).",
            input_schema={
                "type": "object",
                "properties": {
                    "data_source": {
                        "type": "string",
                        "description": "File path to the .xlsx or .csv data file, or raw data description.",
                    },
                    "chart_type": {
                        "type": "string",
                        "enum": ["line", "trend", "bar", "scatter", "pie", "histogram"],
                        "description": "Type of chart to generate (default: 'line' for trend analysis).",
                        "default": "line",
                    },
                    "x_col": {
                        "type": "string",
                        "description": "Optional column name for X-axis (auto-detected if omitted).",
                    },
                    "y_col": {
                        "type": "string",
                        "description": "Optional column name for Y-axis (auto-detected if omitted).",
                    },
                    "title": {
                        "type": "string",
                        "description": "Chart title (e.g., 'Q3 Sales Trend by Month').",
                        "default": "Data Trend Analysis",
                    },
                    "output_image_path": {
                        "type": "string",
                        "description": "Optional destination path for chart PNG.",
                    },
                },
                "required": ["data_source"],
            },
            handler=self._tool_data_analyze_and_plot,
        )

        self._register_tool(
            name="pdf_inspect",
            description=(
                "Inspect and read a local PDF document (.pdf). Extracts metadata, "
                "table of contents/bookmarks, and full text content with page numbers. "
                "Use this when a user uploads or mentions a .pdf file."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to the local .pdf file to read and inspect.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters of text content to extract (default: 5000).",
                        "default": 5000,
                    },
                },
                "required": ["file_path"],
            },
            handler=self._tool_pdf_inspect,
        )

    # ==================== Tool Handlers ====================


    def _tool_rag_search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        try:
            results = self.rag.search(query=query, top_k=int(top_k))
            if not results:
                return {
                    "status": "empty",
                    "message": f"No relevant local knowledge found for: '{query}'.",
                    "results": [],
                }
            items = []
            for r in results:
                items.append({
                    "chunk_id": r.chunk_id,
                    "source": r.source_name,
                    "score": round(float(r.score), 4),
                    "text": r.text,
                })
            return {
                "status": "success",
                "query": query,
                "count": len(items),
                "results": items,
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_rag_ingest_text(self, title: str, content: str) -> dict[str, Any]:
        try:
            safe_title = title.strip()
            if not safe_title.endswith((".md", ".txt")):
                safe_title = f"{safe_title}.md"
            target_path = self.rag.knowledge_dir / safe_title
            target_path.write_text(content, encoding="utf-8")

            # Trigger index rebuild
            res = self.rag.build_index()
            count = res.get("chunk_count", 0) if isinstance(res, dict) else res
            return {
                "status": "success",
                "saved_path": str(target_path),
                "reindexed_chunks": count,
                "message": f"Successfully saved '{safe_title}' and updated LangChain knowledge index with {count} chunks.",
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_rag_rebuild_index(self) -> dict[str, Any]:
        try:
            res = self.rag.build_index()
            count = res.get("chunk_count", 0) if isinstance(res, dict) else res
            return {
                "status": "success",
                "chunk_count": count,
                "message": f"LangChain RAG index rebuilt successfully with {count} chunks.",
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_web_search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        try:
            results = self.web.search(query=query, max_results=int(max_results))
            if not results:
                return {
                    "status": "empty",
                    "message": f"No web search results found for '{query}'.",
                    "results": [],
                }
            items = [
                {"title": r.title, "url": r.url, "snippet": r.snippet}
                for r in results
            ]
            return {
                "status": "success",
                "query": query,
                "count": len(items),
                "results": items,
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_web_crawl_and_ingest(self, url: str) -> dict[str, Any]:
        try:
            doc = self.web.crawl_url_to_knowledge(url)
            count = self.rag.build_index()
            return {
                "status": "success",
                "title": doc.title,
                "url": doc.url,
                "saved_file": str(doc.saved_path),
                "text_chars": doc.text_chars,
                "total_rag_chunks": count,
                "message": f"Crawled '{doc.title}' ({doc.text_chars} chars) and ingested into local knowledge base.",
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_memory_get_profile(self, query: str = "") -> dict[str, Any]:
        try:
            summary = self.memory.short_summary()
            context = self.memory.retrieve_context(query=query)
            return {
                "status": "success",
                "summary": summary,
                "user_preferences": self.memory.data.user_preferences,
                "stable_facts": self.memory.data.stable_facts,
                "relevant_context": context,
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_memory_add_fact(self, fact: str) -> dict[str, Any]:
        try:
            self.memory.add_stable_fact(fact)
            return {
                "status": "success",
                "message": f"Fact saved to local memory: '{fact}'",
                "total_facts": len(self.memory.data.stable_facts),
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_tutor_grammar_check(self, text: str) -> dict[str, Any]:
        """Lightweight heuristic grammar helper / format checker."""
        text = text.strip()
        suggestions = []
        if re.search(r"\bi\b", text):
            suggestions.append("Capitalize lowercase 'i' to 'I'.")
        if text and not text[-1] in ".?!;":
            suggestions.append("Consider adding end-of-sentence punctuation (. / ? / !).")
        if re.search(r"\b(he|she|it)\s+(go|do|have|like)\b", text, re.IGNORECASE):
            suggestions.append("Watch out for third-person singular verb forms (e.g. goes, does, has, likes).")

        return {
            "status": "success",
            "original_text": text,
            "suggestions": suggestions if suggestions else ["No obvious simple grammar errors detected."],
            "guidance": "Encourage the student and suggest natural conversational alternatives.",
        }

    def _tool_vision_analyze_image(self, image_path: str, prompt: str = "") -> dict[str, Any]:
        resolved_path = Path(image_path)
        if not resolved_path.is_absolute():
            resolved_path = self.root_dir / resolved_path

        return {
            "status": "info",
            "image_path": str(resolved_path),
            "message": "Vision model is disabled to prioritize 100% of 8GB VRAM exclusively for the studio audio pipeline (Whisper + Gemma + XTTS).",
        }

    def _tool_excel_inspect(
        self,
        file_path: str,
        sheet_name: str | None = None,
        max_rows: int = 15,
    ) -> dict[str, Any]:
        try:
            return self.excel.inspect(file_path=file_path, sheet_name=sheet_name, max_rows=int(max_rows))
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_excel_modify(
        self,
        action: str,
        file_path: str,
        cell: str | None = None,
        value: Any = None,
        rows: list[Any] | None = None,
        customer_name: str | None = None,
        customer_address: str = "",
        invoice_number: str = "",
        invoice_date: str = "",
        items: list[dict[str, Any]] | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            action = action.lower()
            if action == "write_cell":
                if not cell:
                    raise ValueError("cell coordinate is required for write_cell action (e.g. 'A1').")
                return self.excel.write_cell(file_path=file_path, cell=cell, value=value, output_path=output_path)
            elif action == "append_rows":
                if not rows:
                    raise ValueError("rows list is required for append_rows action.")
                return self.excel.append_rows(file_path=file_path, rows=rows, output_path=output_path)
            elif action == "fill_invoice":
                if not customer_name:
                    raise ValueError("customer_name is required for fill_invoice action.")
                return self.excel.fill_invoice(
                    customer_name=customer_name,
                    customer_address=customer_address,
                    invoice_number=invoice_number,
                    invoice_date=invoice_date,
                    items=items,
                    template_path=file_path if Path(file_path).exists() else None,
                    output_path=output_path,
                )
            else:
                raise ValueError(f"Unsupported excel_modify action: '{action}'. Expected 'write_cell', 'append_rows', or 'fill_invoice'.")
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_excel_synthesize_data(
        self,
        output_path: str,
        records: list[dict[str, Any]],
        columns: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            return self.excel.synthesize_dataset(output_path=output_path, records=records, columns=columns)
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_word_operate(
        self,
        action: str,
        file_path: str,
        replacements: dict[str, str] | None = None,
        title: str = "Document",
        sections: list[dict[str, Any]] | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            action = action.lower()
            if action == "inspect":
                return self.word.inspect(file_path=file_path)
            elif action == "fill_template":
                if not replacements:
                    raise ValueError("replacements dict is required for fill_template action.")
                return self.word.fill_template(template_path=file_path, replacements=replacements, output_path=output_path)
            elif action == "create_document":
                if not sections:
                    raise ValueError("sections list is required for create_document action.")
                return self.word.create_document(output_path=output_path or file_path, title=title, sections=sections)
            else:
                raise ValueError(f"Unsupported word_operate action: '{action}'. Expected 'inspect', 'fill_template', or 'create_document'.")
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_code_inspect(
        self,
        file_path: str,
        start_line: int = 1,
        max_lines: int = 120,
    ) -> dict[str, Any]:
        try:
            return self.code_inspector.inspect_code(file_path=file_path, start_line=int(start_line), max_lines=int(max_lines))
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_data_analyze_and_plot(
        self,
        data_source: str,
        chart_type: str = "line",
        x_col: str | None = None,
        y_col: str | None = None,
        title: str = "Data Trend Analysis",
        output_image_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            return self.visualizer.analyze_and_plot(
                data_source=data_source,
                chart_type=chart_type,
                x_col=x_col,
                y_col=y_col,
                title=title,
                output_image_path=output_image_path,
                theme="dark",
            )
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def _tool_pdf_inspect(self, file_path: str, max_chars: int = 5000) -> dict[str, Any]:
        try:
            return self.pdf.inspect(file_path=file_path, max_chars=int(max_chars))
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    # ==================== In-Process & JSON-RPC API ====================


    def list_tools(self) -> list[dict[str, Any]]:
        """Returns the tool list in standard MCP format."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.inputSchema,
            }
            for tool in self._tools.values()
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        """Returns the resource list in standard MCP format."""
        return [
            {
                "uri": "localai://knowledge/list",
                "name": "Local Knowledge Documents",
                "description": "List of all local files indexed in RAG knowledge base",
                "mimeType": "application/json",
            },
            {
                "uri": "localai://memory/profile",
                "name": "User Memory Profile",
                "description": "User preferences and stable memory facts",
                "mimeType": "application/json",
            },
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "localai://knowledge/list":
            files = [
                {"name": p.name, "size": p.stat().st_size}
                for p in self.rag.knowledge_dir.glob("*")
                if p.is_file()
            ]
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(files, ensure_ascii=False, indent=2),
                    }
                ]
            }
        elif uri == "localai://memory/profile":
            data = {
                "preferences": self.memory.data.user_preferences,
                "stable_facts": self.memory.data.stable_facts,
            }
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(data, ensure_ascii=False, indent=2),
                    }
                ]
            }
        raise ValueError(f"Unknown resource URI: {uri}")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a tool directly by name and return result dictionary."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered in LocalAI MCP Server.")
        tool = self._tools[name]
        args = arguments or {}
        return tool.handler(**args)

    def handle_json_rpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single JSON-RPC 2.0 request."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params", {})

        if not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: method is required"},
            }

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": self.PROTOCOL_VERSION,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": False},
                        },
                        "serverInfo": {
                            "name": self.SERVER_NAME,
                            "version": self.SERVER_VERSION,
                        },
                    },
                }

            elif method == "notifications/initialized" or method == "initialized":
                return None

            elif method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}

            elif method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.list_tools()},
                }

            elif method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments", {})
                result = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result, ensure_ascii=False, indent=2)
                                if isinstance(result, (dict, list))
                                else str(result),
                            }
                        ]
                    },
                }

            elif method == "resources/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"resources": self.list_resources()},
                }

            elif method == "resources/read":
                uri = params.get("uri")
                res = self.read_resource(uri)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": res,
                }

            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method '{method}' not found",
                    },
                }

        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32603,
                    "message": f"Internal error: {exc}",
                    "data": traceback.format_exc(),
                },
            }

    def run_stdio_server(self) -> None:
        """Run standard stdio loop for external MCP clients."""
        sys.stderr.write(f"[{self.SERVER_NAME}] Started MCP Stdio Server.\n")
        sys.stderr.flush()

        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue

                req = json.loads(line)
                resp = self.handle_json_rpc(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
            except Exception as exc:
                sys.stderr.write(f"[{self.SERVER_NAME}] Stdio Error: {exc}\n")
                sys.stderr.flush()


def get_mcp_server(root_dir: Path | None = None) -> LocalAIMCPServer:
    return LocalAIMCPServer(root_dir=root_dir)
