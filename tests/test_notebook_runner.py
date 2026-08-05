import runpy
from pathlib import Path

import nbformat


RUNNER = runpy.run_path(
    Path(__file__).parents[1] / "scripts" / "run_rel_f1_notebook.py"
)


def test_fallback_modes_reduce_the_f1_training_cohort():
    attempt_parameters = RUNNER["attempt_parameters"]

    assert attempt_parameters("full")["TRAIN_CAP"] is None
    assert attempt_parameters("medium")["TRAIN_CAP"] == 1000
    assert attempt_parameters("quick")["TRAIN_CAP"] == 500
    assert attempt_parameters("full")["RELGT_K"] == 64
    assert attempt_parameters("full")["RELGT_CHANNELS"] == 192
    assert attempt_parameters("full")["RELGT_LOCAL_LAYERS"] == 2


def test_notebook_source_signature_ignores_saved_outputs(tmp_path):
    sha256_files = RUNNER["sha256_files"]
    notebook_path = tmp_path / "experiment.ipynb"
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell("value = 1")]
    )
    nbformat.write(notebook, notebook_path)
    source_only_signature = sha256_files([notebook_path])

    notebook.cells[0].execution_count = 1
    notebook.cells[0].outputs = [
        nbformat.v4.new_output("stream", name="stdout", text="saved output\n")
    ]
    nbformat.write(notebook, notebook_path)
    assert sha256_files([notebook_path]) == source_only_signature

    notebook.cells[0].source = "value = 2"
    nbformat.write(notebook, notebook_path)
    assert sha256_files([notebook_path]) != source_only_signature
