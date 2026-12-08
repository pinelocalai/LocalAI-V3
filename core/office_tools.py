from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class ExcelTool:
    """
    Local Excel (.xlsx, .xls) and CSV automation tool.
    Supports reading structure, reading/writing cells, appending rows,
    smart customer invoice auto-filling, and dataset synthesis.
    """

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = (self.root_dir / p).resolve()
        return p

    def _df_to_markdown(self, df) -> str:
        try:
            return df.to_markdown(index=False)
        except Exception:
            # Fallback simple markdown table generator
            cols = [str(c) for c in df.columns]
            lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
            for _, row in df.iterrows():
                row_str = [str(val).replace("\n", " ") for val in row.values]
                lines.append("| " + " | ".join(row_str) + " |")
            return "\n".join(lines)

    def inspect(self, file_path: str, sheet_name: str | None = None, max_rows: int = 20) -> dict[str, Any]:
        """
        Inspect the schema, headers, row count, and sample data of an Excel or CSV file.
        """
        path = self._resolve_path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Excel/CSV file not found: {path}")

        ext = path.suffix.lower()
        if ext == ".csv":
            import pandas as pd
            df = pd.read_csv(path)
            sheets_info = [{"sheet_name": "Sheet1", "rows": len(df), "columns": list(df.columns)}]
            preview_rows = df.head(max_rows).to_dict(orient="records")
            summary = {
                "file": path.name,
                "file_path": str(path),
                "type": "CSV",
                "sheets": sheets_info,
                "active_sheet": "Sheet1",
                "total_rows": len(df),
                "columns": list(df.columns),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "sample_data": preview_rows,
                "markdown_preview": self._df_to_markdown(df.head(max_rows)),
            }
            return summary

        elif ext in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
            import openpyxl
            import pandas as pd

            wb = openpyxl.load_workbook(path, data_only=True, read_only=False)
            sheet_names = wb.sheetnames

            target_sheet = sheet_name if sheet_name and sheet_name in sheet_names else sheet_names[0]
            ws = wb[target_sheet]

            # Convert to pandas DataFrame for clean schema & summary
            df = pd.read_excel(path, sheet_name=target_sheet)

            sheets_info = []
            for name in sheet_names:
                s = wb[name]
                sheets_info.append({"sheet_name": name, "max_row": s.max_row, "max_column": s.max_column})

            wb.close()

            preview_rows = df.head(max_rows).to_dict(orient="records")
            summary = {
                "file": path.name,
                "file_path": str(path),
                "type": "Excel",
                "sheets": sheets_info,
                "active_sheet": target_sheet,
                "total_rows": len(df),
                "columns": list(df.columns),
                "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
                "sample_data": preview_rows,
                "markdown_preview": self._df_to_markdown(df.head(max_rows)),
            }
            return summary

        else:
            raise ValueError(f"Unsupported spreadsheet format '{ext}'. Expected .xlsx or .csv")

    def write_cell(
        self,
        file_path: str,
        cell: str,
        value: Any,
        sheet_name: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Write or update a specific cell (e.g. 'A1', 'B5', 'D10') in an Excel file.
        Preserves formatting and saves to output_path (or in-place if None).
        """
        import openpyxl

        src_path = self._resolve_path(file_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Excel file not found: {src_path}")

        dest_path = self._resolve_path(output_path) if output_path else src_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        wb = openpyxl.load_workbook(src_path)
        target_sheet = sheet_name if sheet_name and sheet_name in wb.sheetnames else wb.active.title
        ws = wb[target_sheet]

        cell_coord = str(cell).strip().upper()
        old_val = ws[cell_coord].value
        ws[cell_coord] = value

        wb.save(dest_path)
        wb.close()

        return {
            "status": "success",
            "file": str(dest_path),
            "sheet": target_sheet,
            "cell": cell_coord,
            "old_value": str(old_val),
            "new_value": str(value),
        }

    def parse_natural_data(self, text: str) -> dict[str, Any]:
        """
        Extract structured key-value fields from freeform natural language text.
        e.g. '黄小天 16岁' -> {'姓名': '黄小天', '年龄': '16岁'}
        e.g. '张三 男 25岁 工程师 15000元' -> {'姓名': '张三', '性别': '男', '年龄': '25岁', '职位': '工程师', '薪资': '15000元'}
        """
        text = str(text or "").strip()
        data: dict[str, Any] = {}

        # 1. Clean out common prompt prefixes like "往里面填充信息", "请填入", etc.
        cleaned = re.sub(r"^(?:请|帮我|麻烦)?(?:往|在)?(?:里面|表格中?|excel中?)?(?:填充|填入|写入|添加|录入|记录)(?:一下|信息|数据)?[:：,\s]*", "", text, flags=re.IGNORECASE).strip()
        if not cleaned:
            cleaned = text

        # 2. Check for explicit key: value or key：value pairs
        kv_pairs = re.findall(r"([a-zA-Z\u4e00-\u9fa5_]+)\s*[:：=]\s*([^\s,，;；]+)", cleaned)
        if kv_pairs:
            for k, v in kv_pairs:
                data[k.strip()] = v.strip()
            return data

        # 3. Heuristic entity extraction for common Chinese/English patterns
        tokens = [t.strip() for t in re.split(r"[,，;；\s]+", cleaned) if t.strip()]
        if not tokens:
            return {"Content": text}

        # Look for age
        age_found = False
        for t in list(tokens):
            m_age = re.search(r"^(\d+)\s*(?:岁|years?|yrs?)$", t, re.IGNORECASE)
            if m_age:
                data["年龄"] = f"{m_age.group(1)}岁"
                tokens.remove(t)
                age_found = True
                break

        # Look for price/currency
        for t in list(tokens):
            m_price = re.search(r"^(\d+(?:\.\d+)?)\s*(?:元|块|RMB|USD|\$)$", t, re.IGNORECASE)
            if m_price:
                data["金额"] = f"{m_price.group(1)}元"
                tokens.remove(t)
                break

        # Look for phone
        for t in list(tokens):
            if re.match(r"^1[3-9]\d{9}$", t):
                data["电话"] = t
                tokens.remove(t)
                break

        # Look for gender
        for t in list(tokens):
            if t in {"男", "女", "Male", "Female", "male", "female"}:
                data["性别"] = t
                tokens.remove(t)
                break

        # Assign remaining tokens intelligently
        if tokens:
            if "姓名" not in data:
                data["姓名"] = tokens.pop(0)

        # If more tokens remain, assign positional fields
        for idx, t in enumerate(tokens, start=1):
            if not age_found and t.isdigit() and int(t) < 120:
                data["年龄"] = f"{t}岁"
                age_found = True
            else:
                data[f"信息_{idx}"] = t

        return data if data else {"Content": text}

    def smart_fill(
        self,
        file_path: str,
        text_or_data: str | dict[str, Any] | list[Any],
        sheet_name: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Smart autonomous filler that parses natural language instructions and appends to Excel/CSV.
        """
        if isinstance(text_or_data, dict):
            row_dict = text_or_data
        elif isinstance(text_or_data, list):
            row_dict = text_or_data[0] if text_or_data and isinstance(text_or_data[0], dict) else {"Data": text_or_data}
        else:
            row_dict = self.parse_natural_data(str(text_or_data))

        res = self.append_rows(file_path=file_path, rows=[row_dict], sheet_name=sheet_name, output_path=output_path)
        res["parsed_data"] = row_dict
        res["message"] = f"Successfully filled data: {json.dumps(row_dict, ensure_ascii=False)}"
        return res

    def append_rows(
        self,
        file_path: str,
        rows: list[list[Any] | dict[str, Any]],
        sheet_name: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Append structured rows to an Excel or CSV file.
        Automatically creates headers and beautiful formatting if empty.
        """
        src_path = self._resolve_path(file_path)
        dest_path = self._resolve_path(output_path) if output_path else src_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if not rows:
            return {"status": "no_op", "message": "No rows provided to append."}

        ext = dest_path.suffix.lower()
        if ext == ".csv":
            import pandas as pd
            if src_path.exists() and src_path.stat().st_size > 0:
                try:
                    df_old = pd.read_csv(src_path)
                    if isinstance(rows[0], dict):
                        df_new = pd.DataFrame(rows)
                    else:
                        df_new = pd.DataFrame(rows, columns=df_old.columns)
                    df_combined = pd.concat([df_old, df_new], ignore_index=True)
                except Exception:
                    df_combined = pd.DataFrame(rows)
            else:
                if isinstance(rows[0], dict):
                    df_combined = pd.DataFrame(rows)
                else:
                    df_combined = pd.DataFrame(rows)

            df_combined.to_csv(dest_path, index=False, encoding="utf-8-sig")
            return {
                "status": "success",
                "file": str(dest_path),
                "appended_count": len(rows),
                "total_rows": len(df_combined),
            }

        else:
            import openpyxl
            from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

            header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
            header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
            regular_font = Font(name="Segoe UI", size=11, color="0F172A")
            thin_border = Border(
                left=Side(style="thin", color="CBD5E1"),
                right=Side(style="thin", color="CBD5E1"),
                top=Side(style="thin", color="CBD5E1"),
                bottom=Side(style="thin", color="CBD5E1"),
            )

            if src_path.exists() and src_path.stat().st_size > 0:
                wb = openpyxl.load_workbook(src_path)
                ws = wb[sheet_name] if sheet_name and sheet_name in wb.sheetnames else wb.active
            else:
                wb = openpyxl.Workbook()
                ws = wb.active
                if sheet_name:
                    ws.title = sheet_name

            # Check if existing sheet is effectively empty
            has_existing_data = False
            raw_headers = []
            if ws.max_row >= 1:
                raw_headers = [cell.value for cell in ws[1] if cell.value is not None and str(cell.value).strip()]
                if raw_headers:
                    has_existing_data = True

            if not has_existing_data:
                # Fresh empty sheet: write formatted headers first
                first_row = rows[0]
                if isinstance(first_row, dict):
                    headers = list(first_row.keys())
                else:
                    headers = [f"Col_{i+1}" for i in range(len(first_row))]

                for col_idx, h in enumerate(headers, start=1):
                    c = ws.cell(row=1, column=col_idx, value=str(h))
                    c.fill = header_fill
                    c.font = header_font
                    c.alignment = Alignment(horizontal="center", vertical="center")
                    c.border = thin_border
                    ws.column_dimensions[openpyxl.utils.get_column_letter(col_idx)].width = max(16, len(str(h)) * 2 + 6)
                ws.row_dimensions[1].height = 28

                # Append data rows starting from row 2
                for r_idx, row_item in enumerate(rows, start=2):
                    if isinstance(row_item, dict):
                        vals = [row_item.get(h, "") for h in headers]
                    else:
                        vals = list(row_item)
                    for col_idx, val in enumerate(vals, start=1):
                        c = ws.cell(row=r_idx, column=col_idx, value=val)
                        c.font = regular_font
                        c.alignment = Alignment(horizontal="left", vertical="center")
                        c.border = thin_border
                    ws.row_dimensions[r_idx].height = 22
            else:
                # Existing sheet with headers: append underneath
                headers = [str(cell.value).strip() for cell in ws[1] if cell.value is not None]
                start_row = ws.max_row + 1
                for r_offset, row_item in enumerate(rows):
                    curr_row = start_row + r_offset
                    if isinstance(row_item, dict):
                        # If row_item has keys not in headers, expand headers
                        for k in row_item.keys():
                            if str(k).strip() not in headers:
                                headers.append(str(k).strip())
                                new_col_idx = len(headers)
                                c = ws.cell(row=1, column=new_col_idx, value=str(k))
                                c.fill = header_fill
                                c.font = header_font
                                c.alignment = Alignment(horizontal="center", vertical="center")
                                c.border = thin_border
                                ws.column_dimensions[openpyxl.utils.get_column_letter(new_col_idx)].width = max(16, len(str(k)) * 2 + 6)

                        vals = [row_item.get(h, "") for h in headers]
                    else:
                        vals = list(row_item)

                    for col_idx, val in enumerate(vals, start=1):
                        c = ws.cell(row=curr_row, column=col_idx, value=val)
                        c.font = regular_font
                        c.alignment = Alignment(horizontal="left", vertical="center")
                        c.border = thin_border
                    ws.row_dimensions[curr_row].height = 22

            wb.save(dest_path)
            wb.close()

            return {
                "status": "success",
                "file": str(dest_path),
                "appended_count": len(rows),
                "new_max_row": ws.max_row,
            }

    def fill_invoice(
        self,
        customer_name: str,
        customer_address: str = "",
        invoice_number: str = "",
        invoice_date: str = "",
        items: list[dict[str, Any]] | None = None,
        template_path: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Intelligent invoice & billing auto-filler.
        Populates customer details, addresses, and line items, computing subtotals and totals.
        """
        import openpyxl
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

        if not output_path:
            output_dir = self.root_dir / "data" / "invoices"
            output_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fa5]", "_", customer_name)
            output_path = str(output_dir / f"Invoice_{safe_name}.xlsx")

        dest = self._resolve_path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        items_list = items or [
            {"description": "AI Consulting & Development", "quantity": 1, "unit_price": 5000.0},
        ]

        if template_path and Path(template_path).exists():
            wb = openpyxl.load_workbook(self._resolve_path(template_path))
            ws = wb.active

            # Search for placeholders like {{NAME}}, {{ADDRESS}}, etc.
            for row in ws.iter_rows():
                for cell in row:
                    if isinstance(cell.value, str):
                        v = cell.value
                        v = v.replace("{{CUSTOMER_NAME}}", customer_name).replace("{{NAME}}", customer_name)
                        v = v.replace("{{ADDRESS}}", customer_address)
                        v = v.replace("{{INVOICE_NO}}", invoice_number).replace("{{INVOICE_NUMBER}}", invoice_number)
                        v = v.replace("{{DATE}}", invoice_date)
                        cell.value = v
        else:
            # Build an elegant, professional invoice workbook
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Invoice"

            # Header styles
            navy_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
            header_font = Font(name="Segoe UI", size=16, bold=True, color="FFFFFF")
            bold_font = Font(name="Segoe UI", size=11, bold=True, color="0F172A")
            regular_font = Font(name="Segoe UI", size=11, color="334155")
            thin_border = Border(
                left=Side(style="thin", color="E2E8F0"),
                right=Side(style="thin", color="E2E8F0"),
                top=Side(style="thin", color="E2E8F0"),
                bottom=Side(style="thin", color="E2E8F0"),
            )

            # Title
            ws.merge_cells("A1:E1")
            title_cell = ws["A1"]
            title_cell.value = "INVOICE / 结算账单"
            title_cell.fill = navy_fill
            title_cell.font = header_font
            title_cell.alignment = Alignment(horizontal="center", vertical="center")
            ws.row_dimensions[1].height = 40

            # Meta Info
            ws["A3"] = "Customer / 客户名称:"
            ws["A3"].font = bold_font
            ws["B3"] = customer_name
            ws["B3"].font = regular_font

            ws["D3"] = "Invoice No / 账单号:"
            ws["D3"].font = bold_font
            ws["E3"] = invoice_number or "INV-2026-001"
            ws["E3"].font = regular_font

            ws["A4"] = "Address / 地址:"
            ws["A4"].font = bold_font
            ws["B4"] = customer_address or "N/A"
            ws["B4"].font = regular_font

            ws["D4"] = "Date / 日期:"
            ws["D4"].font = bold_font
            ws["E4"] = invoice_date or "2026-08-20"
            ws["E4"].font = regular_font

            # Line Items Table Header
            table_headers = ["Item #", "Description / 项目描述", "Qty / 数量", "Unit Price / 单价", "Total / 总额"]
            for col_idx, h in enumerate(table_headers, start=1):
                c = ws.cell(row=6, column=col_idx, value=h)
                c.fill = PatternFill(start_color="3B82F6", end_color="3B82F6", fill_type="solid")
                c.font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
                c.alignment = Alignment(horizontal="center", vertical="center")
                c.border = thin_border
            ws.row_dimensions[6].height = 26

            current_row = 7
            subtotal = 0.0

            for idx, item in enumerate(items_list, start=1):
                desc = str(item.get("description", f"Item {idx}"))
                qty = float(item.get("quantity", 1))
                price = float(item.get("unit_price", 0.0))
                total = qty * price
                subtotal += total

                ws.cell(row=current_row, column=1, value=idx).alignment = Alignment(horizontal="center")
                ws.cell(row=current_row, column=2, value=desc).alignment = Alignment(horizontal="left")
                ws.cell(row=current_row, column=3, value=qty).alignment = Alignment(horizontal="center")
                ws.cell(row=current_row, column=4, value=price).number_format = "#,##0.00"
                ws.cell(row=current_row, column=5, value=f"=C{current_row}*D{current_row}").number_format = "#,##0.00"

                for c_idx in range(1, 6):
                    cell_obj = ws.cell(row=current_row, column=c_idx)
                    cell_obj.font = regular_font
                    cell_obj.border = thin_border

                current_row += 1

            # Summary row
            ws.cell(row=current_row, column=4, value="Grand Total / 总计:").font = bold_font
            ws.cell(row=current_row, column=4).alignment = Alignment(horizontal="right")
            tot_cell = ws.cell(row=current_row, column=5, value=f"=SUM(E7:E{current_row-1})")
            tot_cell.font = Font(name="Segoe UI", size=12, bold=True, color="1E3A8A")
            tot_cell.number_format = "#,##0.00"
            tot_cell.border = thin_border

            # Column dimensions
            ws.column_dimensions["A"].width = 10
            ws.column_dimensions["B"].width = 35
            ws.column_dimensions["C"].width = 14
            ws.column_dimensions["D"].width = 18
            ws.column_dimensions["E"].width = 20

        wb.save(dest)
        wb.close()

        return {
            "status": "success",
            "invoice_path": str(dest),
            "customer": customer_name,
            "address": customer_address,
            "invoice_number": invoice_number,
            "items_count": len(items_list),
            "summary": f"Invoice successfully created and saved to {dest.name}",
        }

    def synthesize_dataset(
        self,
        output_path: str,
        records: list[dict[str, Any]],
        columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Synthesize or convert raw structured data records into a clean Excel/CSV file.
        """
        import pandas as pd

        dest = self._resolve_path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(records)
        if columns:
            df = df.reindex(columns=columns)

        if dest.suffix.lower() == ".csv":
            df.to_csv(dest, index=False, encoding="utf-8-sig")
        else:
            df.to_excel(dest, index=False, engine="openpyxl")

        return {
            "status": "success",
            "file": str(dest),
            "total_records": len(df),
            "columns": list(df.columns),
            "preview": df.head(10).to_dict(orient="records"),
        }


class WordTool:
    """
    Local Word (.docx) document automation tool.
    Supports reading documents, replacing template tags (e.g. {{CUSTOMER_NAME}}),
    and generating structured Word reports and contracts.
    """

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = (self.root_dir / p).resolve()
        return p

    def inspect(self, file_path: str, max_paragraphs: int = 50) -> dict[str, Any]:
        """
        Inspect headings, paragraphs, and tables of a Word document (.docx).
        """
        import docx

        path = self._resolve_path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Word document not found: {path}")

        ext = path.suffix.lower()
        if ext == ".doc":
            raise ValueError(f"Legacy binary Word format (.doc) is not supported directly. Please convert '{path.name}' to .docx or .txt.")

        doc = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        preview_paras = paragraphs[:max_paragraphs]

        tables_info = []
        tables_preview_text = []
        for idx, table in enumerate(doc.tables, start=1):
            rows_data = []
            for row in table.rows[:10]:
                row_cells = [cell.text.strip() for cell in row.cells]
                rows_data.append(row_cells)
                tables_preview_text.append(" | ".join(row_cells))
            tables_info.append({
                "table_index": idx,
                "rows_count": len(table.rows),
                "columns_count": len(table.columns),
                "preview_rows": rows_data,
            })

        preview_body_parts = []
        if preview_paras:
            preview_body_parts.append("\n".join(preview_paras))
        if tables_preview_text:
            preview_body_parts.append("[Tables Data]:\n" + "\n".join(tables_preview_text[:25]))

        full_content_preview = "\n\n".join(preview_body_parts)

        return {
            "status": "success",
            "file": path.name,
            "file_path": str(path),
            "total_paragraphs": len(paragraphs),
            "total_tables": len(doc.tables),
            "sample_paragraphs": preview_paras,
            "tables": tables_info,
            "content_preview": full_content_preview[:5000] if full_content_preview else "(Document is empty)",
        }

    def fill_template(
        self,
        template_path: str,
        replacements: dict[str, str],
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Replace template placeholders (e.g. {{CUSTOMER_NAME}}, {{ADDRESS}}, [DATE])
        in paragraphs and tables of a Word document.
        """
        import docx

        src = self._resolve_path(template_path)
        if not src.exists():
            raise FileNotFoundError(f"Word template not found: {src}")

        dest = self._resolve_path(output_path) if output_path else src
        dest.parent.mkdir(parents=True, exist_ok=True)

        doc = docx.Document(str(src))
        replaced_count = 0

        # Replace in paragraphs
        for para in doc.paragraphs:
            for key, val in replacements.items():
                placeholders = [f"{{{{{key}}}}}", f"[{key}]", f"${{{key}}}", str(key)]
                for ph in placeholders:
                    if ph in para.text:
                        para.text = para.text.replace(ph, str(val))
                        replaced_count += 1

        # Replace in tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for key, val in replacements.items():
                        placeholders = [f"{{{{{key}}}}}", f"[{key}]", f"${{{key}}}", str(key)]
                        for ph in placeholders:
                            if ph in cell.text:
                                cell.text = cell.text.replace(ph, str(val))
                                replaced_count += 1

        doc.save(str(dest))

        return {
            "status": "success",
            "file": str(dest),
            "replacements_applied": replacements,
            "occurrences_replaced": replaced_count,
            "summary": f"Word document template filled and saved to {dest.name}",
        }

    def create_document(
        self,
        output_path: str,
        title: str,
        sections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Generate a professional Word document with headings, paragraphs, bullet points, and tables.
        """
        import docx
        from docx.shared import Inches, Pt, RGBColor

        dest = self._resolve_path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        doc = docx.Document()

        # Title
        heading = doc.add_heading(title, level=0)
        heading.runs[0].font.color.rgb = RGBColor(30, 58, 138)

        for sec in sections:
            sec_title = sec.get("heading", "")
            sec_body = sec.get("content", "")
            table_data = sec.get("table", None)

            if sec_title:
                h = doc.add_heading(sec_title, level=1)
                h.runs[0].font.color.rgb = RGBColor(59, 130, 246)

            if sec_body:
                doc.add_paragraph(sec_body)

            if table_data and isinstance(table_data, list) and len(table_data) > 0:
                # Add table
                headers = list(table_data[0].keys()) if isinstance(table_data[0], dict) else table_data[0]
                t = doc.add_table(rows=1, cols=len(headers))
                t.style = "Table Grid"

                # Header row
                hdr_cells = t.rows[0].cells
                for i, header_text in enumerate(headers):
                    hdr_cells[i].text = str(header_text)
                    hdr_cells[i].paragraphs[0].runs[0].font.bold = True

                # Data rows
                for row_item in (table_data[1:] if isinstance(table_data[0], (list, tuple)) else table_data):
                    row_cells = t.add_row().cells
                    if isinstance(row_item, dict):
                        for i, h in enumerate(headers):
                            row_cells[i].text = str(row_item.get(h, ""))
                    elif isinstance(row_item, (list, tuple)):
                        for i, val in enumerate(row_item):
                            if i < len(row_cells):
                                row_cells[i].text = str(val)

        doc.save(str(dest))

        return {
            "status": "success",
            "file": str(dest),
            "title": title,
            "sections_count": len(sections),
            "summary": f"Word document '{title}' generated at {dest.name}",
        }


class CodeInspectorTool:
    """
    Local code & source file inspector tool.
    Supports inspecting, analyzing, and explaining code files (.py, .js, .ts, .json, .html, .cpp, .sql, etc.).
    """

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = (self.root_dir / p).resolve()
        return p

    def inspect_code(
        self,
        file_path: str,
        start_line: int = 1,
        max_lines: int = 120,
    ) -> dict[str, Any]:
        """
        Read source code with line numbers, check syntax, and analyze structures.
        """
        path = self._resolve_path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Code file not found: {path}")

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="gbk", errors="replace")

        lines = content.splitlines()
        total_lines = len(lines)

        start_idx = max(0, start_line - 1)
        end_idx = min(total_lines, start_idx + max_lines)
        slice_lines = lines[start_idx:end_idx]

        numbered_code = "\n".join(
            f"{i+1:4d} | {line}" for i, line in enumerate(slice_lines, start=start_idx)
        )

        ext = path.suffix.lower()
        syntax_status = "valid"
        if ext == ".py":
            import ast
            try:
                ast.parse(content)
            except SyntaxError as e:
                syntax_status = f"SyntaxError at line {e.lineno}: {e.msg}"

        return {
            "file": path.name,
            "file_path": str(path),
            "extension": ext,
            "total_lines": total_lines,
            "showing_lines": f"{start_line} - {end_idx}",
            "syntax_status": syntax_status,
            "code_snippet": numbered_code,
        }


class PDFTool:
    """
    Local PDF inspection and reading tool using PyMuPDF (pymupdf).

    Extracts:
    - Metadata (title, author, pages)
    - Table of contents / bookmarks
    - Full text content with page numbers (up to 5000 chars preview)

    Requires: pip install pymupdf
    """

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = (self.root_dir / p).resolve()
        return p

    def inspect(self, file_path: str, max_chars: int = 5000) -> dict[str, Any]:
        """
        Inspect a PDF file: extract metadata, table of contents, and full text preview.
        Supports PyMuPDF (pymupdf/fitz), pdfplumber, and pypdf as multi-engine fallbacks.

        Args:
            file_path: Absolute or relative path to the .pdf file.
            max_chars: Maximum characters to include in content_preview (default 5000).

        Returns:
            dict with status, metadata, toc, page_count, and content_preview.
        """
        path = self._resolve_path(file_path)
        if not path.exists():
            return {"status": "error", "error": f"PDF file not found: {path}"}
        if path.suffix.lower() != ".pdf":
            return {"status": "error", "error": f"Not a PDF file: {path.name}"}

        # 1. Try PyMuPDF (pymupdf or fitz)
        try:
            try:
                import pymupdf as fitz_mod  # type: ignore[import]
            except ImportError:
                import fitz as fitz_mod  # type: ignore[import]

            doc = fitz_mod.open(str(path))
            meta = doc.metadata or {}
            page_count = doc.page_count

            # Extract table of contents
            toc_raw = doc.get_toc()
            toc_lines: list[str] = []
            for level, title, page_num in toc_raw[:40]:
                indent = "  " * (level - 1)
                toc_lines.append(f"{indent}• {title} (p.{page_num})")
            toc_text = "\n".join(toc_lines) if toc_lines else "(No table of contents)"

            content_parts: list[str] = []
            total_chars = 0
            pages_read = 0

            for page_num in range(page_count):
                if total_chars >= max_chars:
                    break
                page = doc[page_num]
                text = page.get_text().strip()
                if not text:
                    continue
                header = f"\n--- Page {page_num + 1} ---\n"
                remaining = max_chars - total_chars
                excerpt = text[:remaining]
                content_parts.append(header + excerpt)
                total_chars += len(header) + len(excerpt)
                pages_read += 1

            doc.close()

            content_preview = "".join(content_parts).strip()
            if total_chars >= max_chars:
                content_preview += f"\n\n[Preview truncated at {max_chars} chars. Document has {page_count} pages.]"

            return {
                "status": "success",
                "engine": "pymupdf",
                "file": path.name,
                "file_path": str(path),
                "page_count": page_count,
                "pages_read": pages_read,
                "metadata": {
                    "title": meta.get("title", ""),
                    "author": meta.get("author", ""),
                    "subject": meta.get("subject", ""),
                    "creator": meta.get("creator", ""),
                },
                "table_of_contents": toc_text,
                "content_preview": content_preview,
            }
        except Exception:
            pass  # Fall through to pdfplumber

        # 2. Try pdfplumber fallback
        try:
            import pdfplumber  # type: ignore[import]

            with pdfplumber.open(str(path)) as pdf:
                page_count = len(pdf.pages)
                meta = pdf.metadata or {}
                content_parts = []
                total_chars = 0
                pages_read = 0

                for i, page in enumerate(pdf.pages):
                    if total_chars >= max_chars:
                        break
                    text = page.extract_text() or ""
                    text = text.strip()
                    if not text:
                        continue
                    header = f"\n--- Page {i + 1} ---\n"
                    remaining = max_chars - total_chars
                    excerpt = text[:remaining]
                    content_parts.append(header + excerpt)
                    total_chars += len(header) + len(excerpt)
                    pages_read += 1

                content_preview = "".join(content_parts).strip()
                if total_chars >= max_chars:
                    content_preview += f"\n\n[Preview truncated at {max_chars} chars. Document has {page_count} pages.]"

                return {
                    "status": "success",
                    "engine": "pdfplumber",
                    "file": path.name,
                    "file_path": str(path),
                    "page_count": page_count,
                    "pages_read": pages_read,
                    "metadata": {
                        "title": str(meta.get("Title", "")),
                        "author": str(meta.get("Author", "")),
                        "creator": str(meta.get("Creator", "")),
                    },
                    "table_of_contents": "(Not available in pdfplumber mode)",
                    "content_preview": content_preview,
                }
        except Exception as exc:
            return {
                "status": "error",
                "error": f"PDF extraction failed on all available engines: {exc}. Please install pymupdf via 'pip install pymupdf'.",
            }

