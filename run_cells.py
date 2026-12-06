"""Driver: execute notebook cells one at a time (or a range), saving outputs back to the .ipynb.
Usage: python run_cells.py <start_idx> <end_idx_inclusive>  (0-based cell index among code+markdown cells)
"""
import sys
import io
import nbformat
from nbclient import NotebookClient

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

NB_PATH = r"C:\Users\chait\Downloads\deeplearning\project\cross_dataset_pothole\cross_dataset_pothole.ipynb"

start = int(sys.argv[1])
end = int(sys.argv[2])

nb = nbformat.read(NB_PATH, as_version=4)
nb.metadata["kernelspec"] = {
    "name": "dl314",
    "display_name": "Python 3.14 (deeplearning)",
    "language": "python",
}

client = NotebookClient(
    nb,
    kernel_name="dl314",
    timeout=14400,
    resources={"metadata": {"path": r"C:\Users\chait\Downloads\deeplearning\project\cross_dataset_pothole"}},
)

with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        if i < start or i > end:
            continue
        print(f"=== Executing cell index {i} ===", flush=True)
        try:
            client.execute_cell(cell, i)
        except Exception as e:
            print(f"!!! Cell {i} FAILED: {e}", flush=True)
            nbformat.write(nb, NB_PATH)
            sys.exit(1)
        for out in cell.get("outputs", []):
            try:
                if out.get("output_type") == "stream":
                    print(out.get("text", ""), end="", flush=True)
                elif out.get("output_type") == "error":
                    print("ERROR:", "\n".join(out.get("traceback", [])), flush=True)
            except Exception:
                pass
        nbformat.write(nb, NB_PATH)

nbformat.write(nb, NB_PATH)
print("=== Done, notebook saved ===", flush=True)
