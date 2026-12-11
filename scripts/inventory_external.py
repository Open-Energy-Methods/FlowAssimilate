"""Read-only inventory of the actual HDF5 container, no raw values emitted."""
import json,sys
import h5py
from flowassimilate.external_audit import checksum,SHA256

p=sys.argv[1]
assert checksum(p)==SHA256
with h5py.File(p,"r") as f:
    print("ROOT",json.dumps(list(f.keys())[:40]))
    print("ROOT_ATTR_KEYS",json.dumps(list(f.attrs.keys())))
    count=[0]
    def visitor(name,obj):
        count[0]+=1
        if count[0]<=50:
            z={"path":name,"type":type(obj).__name__,"attrs":list(obj.attrs.keys())}
            if isinstance(obj,h5py.Dataset):
                z.update(shape=list(obj.shape),dtype=str(obj.dtype),chunks=obj.chunks)
            print("NODE",json.dumps(z))
    f.visititems(visitor)
    print("TOTAL_NODES",count[0])
