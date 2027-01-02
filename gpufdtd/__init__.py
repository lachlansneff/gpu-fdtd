"""Fast FDTD field solver for small antennas on one NVIDIA GPU"""
from .sim import Sim, C0, E0, M0
from .grid import mesh
from .engine import release
from .sweep import sweep
