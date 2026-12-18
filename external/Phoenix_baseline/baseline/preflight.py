import argparse,importlib.util,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--checkpoint');a=p.parse_args()
mods=['torch','torchvision','numpy','cv2','PIL','scipy','FastGeodis']
r={'dependencies':{m:importlib.util.find_spec(m) is not None for m in mods}}
if r['dependencies']['torch']:
 import torch
 r.update(torch=torch.__version__,cuda=torch.cuda.is_available())
r['checkpoint_exists']=bool(a.checkpoint and Path(a.checkpoint).is_file())
print(json.dumps(r,indent=2));raise SystemExit(0 if all(r['dependencies'].values()) and r['checkpoint_exists'] else 2)
