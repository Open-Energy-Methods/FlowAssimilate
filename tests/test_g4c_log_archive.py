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


def test_full_aggregate_archive_cross_checks_log_subset():
    root=Path(__file__).resolve().parents[1]/"results/g4c_archive"
    archive=lambda name: json.loads((root/(name+".json")).read_text())
    records=archive("aggregates_8")+archive("aggregates_24")
    pairs=archive("pairs")
    akeys=("budget","scenario","phase","model")
    pkeys=("budget","scenario","phase","reference","metric")
    idx=lambda rows,keys:{tuple(r[k] for k in keys):r for r in rows}
    full=idx(records,akeys)
    fullpairs=idx(pairs,pkeys)
    assert len(records)==len(full)==64
    assert len(pairs)==len(fullpairs)==144
    # Compare exact shared numeric fields, rather than recalculate raw metrics.
    for row in load()["aggregates"]:
        assert all(full[tuple(row[k] for k in akeys)][k]==v for k,v in row.items())
    for row in load()["logged_pairs"]:
        assert fullpairs[tuple(row[k] for k in pkeys)]==row
    manifest=archive("manifest")
    assert manifest["audit_byte_identical"] is True
    assert manifest["replayed_audit"]==load()["audit"]
    leads=[row for p in root.glob("lead_*.json") for row in json.loads(p.read_text())]
    assert len(leads)==1256
    assert len(idx(leads,("budget","scenario","model","phase","step")))==1256
