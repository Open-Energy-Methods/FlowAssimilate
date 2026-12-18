import copy,json
from pathlib import Path
import pytest
from flowassimilate.robustness import TEST
from flowassimilate.robustness_sharded import (
    N_SHARDS,ids_for,merge_shards,verify_lock,replay_check)

def test_original_lock_replay():
    path=Path(__file__).resolve().parents[1]/"docs/g4c_interrupted_lock.json"
    original=json.loads(path.read_text())
    m=verify_lock(original)
    assert m["selection"]["candidate"]==[.001,1.,1.]
    replay_check(original,original)
    bad=copy.deepcopy(original);bad["manifest"]["seed"]+=1
    with pytest.raises(ValueError,match="digest"):
        verify_lock(bad)

def test_complete_disjoint_shards():
    assert tuple(i for shard in range(N_SHARDS) for i in ids_for(shard))==TEST
    assert all(len(ids_for(shard))==3 for shard in range(N_SHARDS))
    with pytest.raises(ValueError):ids_for(N_SHARDS)

def shards():
    return [dict(shard=i,ids=list(ids_for(i)),lock_sha256="hash",commit="sha",
        records=[dict(row=j) for j in ids_for(i)]) for i in range(N_SHARDS)]

def test_merge_in_canonical_order():
    s=shards()
    assert [r["row"] for r in merge_shards(s[::-1],"hash","sha")]==list(TEST)

@pytest.mark.parametrize("mutation",["missing","duplicate","wrong_lock","wrong_commit","foreign_row","wrong_ids"])
def test_merge_rejects_bad_shards(mutation):
    s=shards()
    if mutation=="missing":s.pop()
    elif mutation=="duplicate":s.append(copy.deepcopy(s[0]))
    elif mutation=="wrong_lock":s[0]["lock_sha256"]="bad"
    elif mutation=="wrong_commit":s[0]["commit"]="bad"
    elif mutation=="foreign_row":s[0]["records"][0]["row"]=123
    else:s[0]["ids"][0]=123
    with pytest.raises(ValueError):merge_shards(s,"hash","sha")
