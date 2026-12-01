"""Candidate whole-layer replay on the frozen v4 snapshot and the published gate/up kernels."""
from pathlib import Path
import sys

EXPERIMENTS = Path(__file__).resolve().parents[3]
PROBE = EXPERIMENTS / "2026-11-26-peer-read-probe"
REPLAY = EXPERIMENTS / "2026-11-23-replay"
sys.path[:0] = [str(REPLAY), str(PROBE)]

from .paths import build_paths
from .layer import ARMS, build
