import runpy
from pathlib import Path


RUNNER = runpy.run_path(
    Path(__file__).parents[1] / "scripts" / "run_rel_f1_notebook.py"
)


def test_fallback_modes_reduce_the_f1_training_cohort():
    attempt_parameters = RUNNER["attempt_parameters"]

    assert attempt_parameters("full")["TRAIN_CAP"] is None
    assert attempt_parameters("medium")["TRAIN_CAP"] == 1000
    assert attempt_parameters("quick")["TRAIN_CAP"] == 500
