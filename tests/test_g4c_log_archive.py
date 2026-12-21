import json
from pathlib import Path
import pytest
from scripts.check_g4c_log import check

def load():
    return json.loads((Path(__file__).resolve().parents[1]/
                       "results/g4c_log_summary.json").read_text())


def test_complete_transcription():
    assert check(load())=={"aggregates":64,"logged_pairs":96,
                           "reported_scientific_gate":True}


@pytest.mark.parametrize("error", ["duplicate", "missing", "value", "time"])
def test_corrupt_transcription_rejected(error):
    d=load()
    if error=="duplicate":
        d["aggregates"].append(d["aggregates"][0])
    elif error=="missing":
        d["logged_pairs"].pop()
    elif error=="value":
        d["logged_pairs"][0]["difference"]+=1
    else:
        d["logged_pairs"][0]["steps"].pop()
    with pytest.raises(ValueError):
        check(d)
