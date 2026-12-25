"""Identify the exact local files and their embedded GGUF tokenizers."""
import hashlib
import mmap
from pathlib import Path
import struct

from guard import ROOT, check, write

Q = "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"
N = "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL"


def files():
    base = Path.home()/"Models"
    return [base/Q, *(base/N/f"{N}-0000{i}-of-00002.gguf" for i in (1, 2))]


def metadata(file):
    with file.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        def integer(fmt):
            return struct.unpack(fmt, data.read(struct.calcsize(fmt)))[0]

        def string():
            return data.read(integer("<Q"))

        def skip(kind, count=1):
            if kind == 8:
                for _ in range(count):
                    length = integer("<Q")
                    data.seek(length, 1)
            elif kind == 9:
                for _ in range(count):
                    skip(integer("<I"), integer("<Q"))
            else:
                data.seek(count * [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind], 1)

        check(data.read(4) == b"GGUF" and integer("<I") == 3, "GGUF v3 required")
        fields = {"tensors": integer("<Q")}
        token = hashlib.sha256()
        for _ in range(integer("<Q")):
            start = data.tell()
            key = string().decode()
            kind = integer("<I")
            if key in ("general.name", "general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre"):
                check(kind == 8, key)
                fields[key] = string().decode()
            elif kind == 4 and (key.endswith(".context_length") or key == "general.file_type"):
                fields[key] = integer("<I")
            else:
                skip(kind)
            if key.startswith("tokenizer."):
                token.update(data[start:data.tell()])
        fields["tokenizer_sha256"] = token.hexdigest()
        fields["size"] = len(data)
        return fields


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    write(ROOT/"gguf.json", {p.name: metadata(p) for p in files()})
    with (ROOT/"models.sha256").open("x") as out:
        for p in files():
            with p.open("rb") as f:
                print(hashlib.file_digest(f, "sha256").hexdigest(), p, file=out, flush=True)
