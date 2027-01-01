import argparse,json
from .inventory import inventory
from .budget import qwen_budget

p=argparse.ArgumentParser()
s=p.add_subparsers(dest="cmd",required=True)
i=s.add_parser("inventory"); i.add_argument("folder")
b=s.add_parser("budget"); b.add_argument("--context",type=int,default=512); b.add_argument("--rank",type=int,default=1024); b.add_argument("--embedding-rank",type=int,default=512)
a=p.parse_args()
print(json.dumps(inventory(a.folder) if a.cmd=="inventory" else qwen_budget(a.context,a.rank,a.embedding_rank),indent=2))
