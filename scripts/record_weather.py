"""Record live Kalshi weather books and trades for the paper simulator.

Run it on a machine that stays on. Restarting is safe: files are appended to.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

from kalshi_trader.paper.recorder import PublicApi, Recorder, RecordWriter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/live"))
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--poll", type=float, default=1.0, help="seconds between book snapshots")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    writer = RecordWriter(args.out)
    recorder = Recorder(PublicApi(), writer.write, poll_s=args.poll)
    try:
        recorder.run(args.minutes * 60)
    finally:
        writer.close()
        logging.info("stopped: %s", recorder.stats)


if __name__ == "__main__":
    main()
