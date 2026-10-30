"""Counting green and red fluorescent bacterial colonies on agar plates.

Typical use from Python::

    from semafor import load_plate, detect

    plate = load_plate("data/plates/20251204_d1.png")
    colonies = detect(plate)
    print(colonies["label"].value_counts())
"""

from semafor.detection import Params, detect
from semafor.plates import Plate, load_plate, read_colonies, write_colonies

__all__ = ["Params", "Plate", "detect", "load_plate", "read_colonies", "write_colonies"]
