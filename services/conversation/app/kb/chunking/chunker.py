# import json
# from pathlib import Path

# for path in sorted(Path("data/kb_review_inputs").glob("*.json")):
#     with path.open(encoding="utf-8") as f:
#         data = json.load(f)

#     print(f"\n{'=' * 70}")
#     print(path.name)
#     print("=" * 70)

#     def inspect(value, prefix="root", depth=0):
#         if isinstance(value, dict):
#             for key, child in value.items():
#                 print(
#                     f"{'  ' * depth}{prefix}.{key}: "
#                     f"{type(child).__name__}"
#                 )
#                 if isinstance(child, (dict, list)):
#                     inspect(child, f"{prefix}.{key}", depth + 1)

#         elif isinstance(value, list):
#             print(f"{'  ' * depth}{prefix}: list[{len(value)}]")
#             if value:
#                 inspect(value[0], f"{prefix}[0]", depth + 1)

#     inspect(data)

import json
from pathlib import Path
from collections import defaultdict

def inspect(value, path="root", signatures=None):
    if signatures is None:
        signatures = defaultdict(list)

    if isinstance(value, dict):
        signatures[path].append(tuple(sorted(value.keys())))

        for key, child in value.items():
            inspect(child, f"{path}.{key}", signatures)

    elif isinstance(value, list):
        for index, child in enumerate(value):
            inspect(child, f"{path}[]", signatures)

    return signatures


for file in sorted(Path("data/kb_review_inputs").glob("*.json")):
    with file.open(encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n{'=' * 75}")
    print(file.name)
    print("=" * 75)

    signatures = inspect(data)

    for path, variants in sorted(signatures.items()):
        unique = list(dict.fromkeys(variants))

        if len(unique) > 1:
            print(f"\n{path} — {len(unique)} different structures")

        for i, keys in enumerate(unique, 1):
            print(f"  Structure {i}: {', '.join(keys)}")