from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "width384-first4"))
from run import ARMS, acquire, run, train

if __name__ == "__main__":
    for seed in range(611, 619):
        for width in (256, 320):
            folder = OUT / str(width)
            folder.mkdir(exist_ok=True)
            trunk = acquire(seed, width, folder)
            for arm in ARMS:
                run(seed, arm, trunk, folder)
            train._CK.clear()
            print(f"width={width} seed={seed} three validated branches complete", flush=True)
