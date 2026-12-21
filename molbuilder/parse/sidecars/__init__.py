"""Sidecar FileParsers — molbuilder JSON sidecars.

Each module here defines exactly one :class:`FileParser` subclass
returning a :class:`SidecarResult`.  Adding a new sidecar kind is
two steps: new module here, import + ``register`` below.

The readers of a calculation's own records -- its description and its
plan, read through their owners' doors -- sit on those records' floors
(`task_reader`, `jobset.sweep_reader`), and the surfaces register them at
start (`calculation.register_readers`, `execution/architecture.md` § 2.1).
"""

from molbuilder.parse.registry import register
from .fc_sweep import FcSweepRecordFileParser
from .raman_stages import RamanStagesRecordFileParser
from .molstruct import MolstructSidecarFileParser
from .spectra import SpectraSidecarFileParser
from .transport import TransportRecordFileParser
from .run_points import RunPointsFileParser
from .notified import NotifiedFileParser


register(MolstructSidecarFileParser)
register(SpectraSidecarFileParser)
register(TransportRecordFileParser)
# A SIESTA vibration's displacement sweep (`engines/vibration.md` § 5.9) --
# the transport record's twin, offered at the calculation root.
register(FcSweepRecordFileParser)
# Its Raman across the stages (`engines/vibration.md` § 5.12, part 0.1,
# item 7) -- the sweep record's twin, read by a script.
register(RamanStagesRecordFileParser)
# A run of points' index -- every point of a transport rung's run, every
# call of a SIESTA vibration's (`execution/runs-of-points.md` § 2.3),
# offered in the run.
register(RunPointsFileParser)
register(NotifiedFileParser)

__all__ = [
    "FcSweepRecordFileParser",
    "MolstructSidecarFileParser",
    "RamanStagesRecordFileParser",
    "SpectraSidecarFileParser",
    "TransportRecordFileParser",
    "RunPointsFileParser",
]
