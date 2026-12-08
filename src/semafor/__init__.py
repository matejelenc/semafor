"""Counting green (cy2) and red (cy3) fluorescent bacterial colonies on agar plates.

Typical use::

    from semafor import load_plate, count_colonies

    plate = load_plate("data/plates/20251204_d1.png")
    colonies = count_colonies(plate)
    print(colonies["label"].value_counts())
"""

from semafor.count import count_colonies
from semafor.plates import Plate, load_plate

__all__ = ["Plate", "count_colonies", "load_plate"]
