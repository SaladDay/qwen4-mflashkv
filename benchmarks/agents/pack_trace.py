"""Package exact Distill inputs for a private, variable-length replay on physical NVMe."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

from transformers import AutoTokenizer

from tasks import manifest


def pack(root, output, tokenizer):
    rows = []
    for i, spec in enumerate(manifest()[20:84], 20):
        folder = root / "swe" / "distill" / str(i)
        episode = json.loads((folder / "score.json").read_text())
        trace = json.loads((folder / "prompt.json").read_text())
        call = trace["call"]
        tokens = tokenizer.apply_chat_template(trace["messages"], tokenize=True, add_generation_prompt=True,
                                               return_dict=False, enable_thinking=True)
        lengths = [g[0] for g in episode["generations"]]
        if (episode["id"] != spec["instance_id"] or episode["arm"] != "distill"
                or len(tokens) != max(n for n in lengths if n <= 65536)
                or call != lengths.index(len(tokens)) + 1):
            raise ValueError(folder)
        rows.append(dict(task=episode["id"], ids=tokens, input=len(tokens), call=call,
                         sha256=sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()))
    with gzip.open(output, "xt") as dst:
        for row in rows:
            print(json.dumps(row), file=dst)


if __name__ == "__main__":
    os.umask(0o077)
    tok = AutoTokenizer.from_pretrained(os.environ["QWEN4_MODEL_PATH"], trust_remote_code=True)
    pack(Path(sys.argv[1]), sys.argv[2], tok)
