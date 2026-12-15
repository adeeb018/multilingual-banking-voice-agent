
import json
import sys
from pathlib import Path


def inspect_blocks(blocks, location="root"):
    for index, block in enumerate(blocks):
        block_type = block.get("type")

        if block_type == "table":
            rows = block.get("rows", [])

            print(f"\n{'=' * 60}")
            print(f"TABLE at {location}, index={index}")
            print(f"Rows: {len(rows)}")

            for row_index, row in enumerate(rows):
                cells = row.get("cells", [])

                print(f"\nRow {row_index}: {len(cells)} cells")

                for cell_index, cell in enumerate(cells):
                    content = cell.get("content", [])

                    texts = [
                        item.get("text", item.get("title", ""))
                        for item in content
                    ]

                    print(
                        f"  Cell {cell_index}: "
                        f"{' | '.join(texts)}"
                    )

                    inspect_blocks(
                        content,
                        f"{location}/table[{index}]/"
                        f"row[{row_index}]/cell[{cell_index}]"
                    )

        elif block_type == "heading":
            title = block.get("title", "Untitled")

            inspect_blocks(
                block.get("content", []),
                f"{location}/{title}/content"
            )

            inspect_blocks(
                block.get("children", []),
                f"{location}/{title}/children"
            )


def main():
    if len(sys.argv) < 2:
        print("Usage: python inspect_tables.py <json-file>")
        return

    path = Path(sys.argv[1])

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    inspect_blocks(data.get("content", []))
    inspect_blocks(data.get("sections", []))


if __name__ == "__main__":
    main()
