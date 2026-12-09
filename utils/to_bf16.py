"""Copy a lerobot `pretrained_model` directory with the float32 weights stored in bfloat16 (other dtypes unchanged).

    python utils/to_bf16.py <pretrained_model dir> <new dir>
"""

import sys, shutil, os, torch
from safetensors import safe_open
from safetensors.torch import save_file
src, dst = sys.argv[1], sys.argv[2]
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("model.safetensors"))
out = {}
with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
    meta = f.metadata()
    for k in f.keys():
        t = f.get_tensor(k)
        out[k] = t.to(torch.bfloat16) if t.dtype == torch.float32 else t
save_file(out, os.path.join(dst, "model.safetensors"), metadata=meta)
print("ok", len(out))
