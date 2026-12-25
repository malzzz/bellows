"""Run each registry mapping alone. Do not issue completion traffic."""
from pathlib import Path

from guard import Guard, ROOT, lock, write


def models():
    return [Path(s.split(maxsplit=1)[1]) for s in (ROOT/"models.sha256").read_text().splitlines()]


def qualify_pairs():
    for pair in [[2, 3], [0, 1]]:
        folder = ROOT / ("pair" + str(pair[0]))
        folder.mkdir()
        meta = dict(arm="map", status="failed")
        try:
            with Guard(folder, meta) as g:
                g.launch("solo", pair, 3, 8192, models()[0], 512, False, True, 3600)
            meta["status"] = "verified"
        finally:
            write(folder/"manifest.json", meta)


if __name__ == "__main__":
    with lock():
        qualify_pairs()
