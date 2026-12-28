
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NOTEBOOK_PATH = (
    ROOT / "notebooks" / "BreastMRI_AI_Training.ipynb"
)

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    notebook = json.load(f)

for cell in notebook.get("cells", []):

    if cell.get("cell_type") == "code":

        cell["outputs"] = []
        cell["execution_count"] = None

    cell.pop("attachments", None)

    cell["metadata"] = {}

notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python"
    }
}

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:

    json.dump(
        notebook,
        f,
        ensure_ascii=False,
        indent=1
    )

print("NOTEBOOK CLEANED SUCCESSFULLY")
print("Total cells:", len(notebook["cells"]))
