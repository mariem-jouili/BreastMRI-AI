
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NOTEBOOK_PATH = (
    ROOT / "notebooks" / "BreastMRI_AI_Training.ipynb"
)

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    notebook = json.load(f)

cells = notebook.get("cells", [])

output_count = 0
image_count = 0
attachment_count = 0
execution_count = 0

for cell in cells:

    outputs = cell.get("outputs", [])

    output_count += len(outputs)

    if cell.get("execution_count") is not None:
        execution_count += 1

    attachment_count += len(
        cell.get("attachments", {})
    )

    for output in outputs:

        data = output.get("data", {})

        for mime_type in data:

            if mime_type.startswith("image/"):
                image_count += 1

print("=== NOTEBOOK SECURITY AUDIT ===")

print("Total cells:", len(cells))
print("Cell outputs:", output_count)
print("Embedded images:", image_count)
print("Attachments:", attachment_count)
print("Executed cells:", execution_count)

if (
    output_count == 0
    and image_count == 0
    and attachment_count == 0
    and execution_count == 0
):
    print("OUTPUT AUDIT PASSED")
else:
    print("NOTEBOOK CLEANING REQUIRED")
