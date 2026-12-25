"""Load-only logging at verbose level. Never send user prompts to these workers."""
from capture import lock
from guard import Guard, ROOT, write
from qualify import models


if __name__ == "__main__":
    with lock():
        for case, model, slots in zip(("burst", "nemo"), models(), (4, 3)):
            folder = ROOT / ("diagnostic-" + case)
            folder.mkdir()
            meta = dict(arm="map", status="failed")
            try:
                with Guard(folder, meta) as g:
                    g.launch("diagnostic", [0, 1, 2, 3], slots, 262144, model, 512, False, True, 3600)
                meta["status"] = "verified"
            finally:
                write(folder/"manifest.json", meta)
