
from docx import Document
from docx.oxml.ns import qn
from pathlib import Path
import sys


def inspect_table(table, table_number):
    print(f"\n{'=' * 65}")
    print(f"TABLE {table_number}")
    print(f"Rows: {len(table.rows)}")

    for row_index, row in enumerate(table.rows):
        details = []

        for cell_index, cell in enumerate(row.cells):
            tc = cell._tc
            tc_pr = tc.tcPr

            grid_span = tc_pr.find(qn("w:gridSpan"))
            v_merge = tc_pr.find(qn("w:vMerge"))

            colspan = (
                int(grid_span.get(qn("w:val")))
                if grid_span is not None else 1
            )

            rowspan = "none"

            if v_merge is not None:
                rowspan = v_merge.get(qn("w:val")) or "continue"

            text = cell.text.replace("\n", " ").strip()

            details.append(
                f"Cell {cell_index}: "
                f"text={text!r}, "
                f"colspan={colspan}, "
                f"vMerge={rowspan}"
            )

        print(f"\nRow {row_index}:")
        for detail in details:
            print("  ", detail)


def main():
    if len(sys.argv) < 2:
        print("Usage: python check_table_structure.py <docx-file>")
        return

    document = Document(Path(sys.argv[1]))

    for index, table in enumerate(document.tables):
        inspect_table(table, index)


if __name__ == "__main__":
    main()
