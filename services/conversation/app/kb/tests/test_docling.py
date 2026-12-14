
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)

def find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (
            (candidate / "docs" / "knowledge_base").is_dir()
            and (candidate / "services" / "conversation").is_dir()
        ):
            return candidate

    raise RuntimeError("Could not locate project root")


PROJECT_ROOT = find_project_root(Path(__file__).resolve())

pdf_path = (
    PROJECT_ROOT
    / "docs"
    / "knowledge_base"
    / "rates-at-a-glance_23rdApr'2026 - Copy.pdf"
)

print("PDF path:", pdf_path)
print("PDF exists:", pdf_path.is_file())

if not pdf_path.is_file():
    raise FileNotFoundError(pdf_path)

options = PdfPipelineOptions(
    do_ocr=False,
    do_table_structure=True,
)

options.table_structure_options.mode = TableFormerMode.ACCURATE
options.table_structure_options.do_cell_matching = False

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=options
        )
    }
)

result = converter.convert(pdf_path)
document = result.document

print("Tables detected:", len(document.tables))


TARGET_TABLES = {2, 4, 5, 10}  # 1-based table numbers

for index, table in enumerate(document.tables, start=1):
    if index not in TARGET_TABLES:
        continue

    print(f"\n{'=' * 60}")
    print(f"TABLE {index}")

    for provenance in table.prov:
        print(f"Page: {provenance.page_no}")

    print(f"Dimensions: {table.data.num_rows} rows x {table.data.num_cols} columns")

    for cell in table.data.table_cells:
        text = " ".join(cell.text.split())
        print(
            f"R{cell.start_row_offset_idx}:"
            f"C{cell.start_col_offset_idx} "
            f"[rowspan={cell.row_span}, colspan={cell.col_span}] "
            f"{text[:150]}"
        )

    print("\nDATAFRAME:")
    print(table.export_to_dataframe(doc=document).to_string(index=False))

