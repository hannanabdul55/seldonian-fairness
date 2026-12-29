"""Which states are open to the builders and which ten stay sealed.

The ten are drawn by a fixed seed from every state except Georgia and North Carolina, which an
earlier trial already used. Sealed states and the whole of 2025 are not downloaded until the
models are frozen: `python download.py --open-the-seal` is the only way to fetch them.
"""
import random

ALL = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV "
       "NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split()
SEALED = sorted(random.Random(20261229).sample([s for s in ALL if s not in ("GA", "NC")], 10))
OPEN = [s for s in ALL if s not in SEALED]
OPEN_YEARS = tuple(range(2018, 2025))
SEALED_YEAR = 2025

if __name__ == "__main__":
    print("sealed:", *SEALED)
    print("open:", *OPEN)
