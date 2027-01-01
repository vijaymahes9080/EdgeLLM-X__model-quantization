"""Read-only safetensors header inventory; never loads full model weights."""
import json, struct
from pathlib import Path
from collections import defaultdict
import re

def inventory(folder):
    groups=defaultdict(list)
    files=sorted(Path(folder).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError("No local .safetensors shards")
    for p in files:
        with p.open("rb") as f:
            prefix=f.read(8)
            if len(prefix)!=8: raise ValueError("Truncated header")
            size=struct.unpack("<Q",prefix)[0]
            if size>64*1024*1024 or size>p.stat().st_size-8: raise ValueError("Invalid header size")
            header=json.loads(f.read(size))
        for name,meta in header.items():
            if name=="__metadata__": continue
            shape=tuple(meta["shape"])
            if len(shape)!=2: continue
            m=re.search(r"(?:^|\.)layers\.(\d+)\.(.*)",name)
            family=m.group(2) if m else name
            groups[(family,shape,meta["dtype"])].append({"name":name,"shard":p.name})
    return [{"family":key[0],"shape":key[1],"dtype":key[2],"tensors":value} for key,value in sorted(groups.items())]
