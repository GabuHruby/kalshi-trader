"""Archived National Blend of Models (NBM) forecasts of the daily high.

NOAA's NBM is the statistical blend most weather traders start from. Its "NBP"
text bulletin gives, per station, the mean, standard deviation and five
percentiles (10/25/50/75/90) of each day's high. The "NBS" bulletin of the same run
adds a single best estimate and temperatures every 3 hours. NOAA keeps every past
bulletin in a public S3 bucket, unedited, so we can see what was forecast at the time.

Look-ahead protection: each forecast carries ``available_at``, the time its file
was written to the bucket (S3 ``Last-Modified``), not the nominal run time. A
07:00 UTC run is typically readable around 08:15. A backtest may use a forecast
only once ``available_at`` has passed. If NOAA re-uploaded an old file, its
timestamp is late, which drops the forecast instead of leaking it.

A bulletin file is ~35 MB for ~9,000 stations of which we need seven. Stations
are sorted by id, so :class:`NbmArchive` finds each one by reading small byte
ranges: first where it was last time, then by bisection.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
CYCLES = (1, 7, 13, 19)  # the runs whose NBP bulletin carries temperature percentiles
PERCENTILES = {"TXNP1": "p10", "TXNP2": "p25", "TXNP5": "p50", "TXNP7": "p75", "TXNP9": "p90"}

# NOAA dropped the version tag from the header in mid-November 2026.
_HEADER = re.compile(
    rb"^ ?(\S+) +NBM +(?:V(\S+) +)?NB[PS] GUIDANCE +(\d+)/(\d+)/(\d+) +(\d\d)00 UTC", re.M
)
# Last row we read of each bulletin: a block without it was cut off.
_LAST_ROW = {"nbp": "TXNP9", "nbs": " TMP"}


@dataclass(frozen=True)
class HighForecast:
    station: str
    run: datetime
    available_at: datetime
    target_date: date  # local calendar day whose high is forecast
    version: str
    mean: float
    sd: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float


def _row(block: str, name: str) -> list[int]:
    for line in block.splitlines():
        if line.strip().startswith(name + " "):
            return [int(x) for x in line.strip()[len(name):].replace("|", " ").split()]
    raise ValueError(f"row {name} missing")


def parse_block(block: str, available_at: datetime, max_days: int = 2) -> list[HighForecast]:
    """Daily highs from one station's NBP block.

    Columns alternate between the overnight low (valid 12 UTC) and the daytime
    high (valid 00 UTC). For US stations a high valid at 00 UTC on day D+1 is
    the high of local day D.
    """
    m = _HEADER.search(block.encode())
    if m is None:
        raise ValueError("no NBP header")
    station, version = m[1].decode(), (m[2] or b"untagged").decode()
    run = datetime(int(m[5]), int(m[3]), int(m[4]), int(m[6]), tzinfo=timezone.utc)
    hours = _row(block, "FHR")
    rows = {k: _row(block, k) for k in ("TXNMN", "TXNSD", *PERCENTILES)}
    if any(len(v) != len(hours) for v in rows.values()):
        raise ValueError(f"{station} {run}: ragged temperature rows")
    out = []
    for i, h in enumerate(hours):
        valid = run + timedelta(hours=h)
        if valid.hour != 0:
            continue
        out.append(
            HighForecast(
                station=station, run=run, available_at=available_at,
                target_date=(valid - timedelta(days=1)).date(), version=version,
                mean=rows["TXNMN"][i], sd=rows["TXNSD"][i],
                **{col: rows[k][i] for k, col in PERCENTILES.items()},
            )
        )
        if len(out) == max_days:
            break
    return out


def parse_nbs_block(block: str, tz: str, max_days: int = 2) -> dict[date, dict[str, float]]:
    """``txn`` and ``t3h_max`` per local day from one station's NBS block.

    NBM's daytime high covers roughly 7 AM to 1 AM Eastern, but Kalshi settles
    on the whole midnight-to-midnight day (standard time all year). When a cold
    front arrives at dawn the high is set overnight, outside NBM's window.
    ``t3h_max`` is the highest 3-hourly temperature inside the settlement day,
    counting only hours still ahead of the run.
    """
    m = _HEADER.search(block.encode())
    if m is None:
        raise ValueError("no NBS header")
    run = datetime(int(m[5]), int(m[3]), int(m[4]), int(m[6]), tzinfo=timezone.utc)
    lines = {ln[1:4]: ln for ln in block.splitlines()[1:] if len(ln) > 5}
    if not {"FHR", "TXN", "TMP"} <= lines.keys():
        raise ValueError(f"{m[1].decode()} {run}: NBS rows missing")

    def cells(name: str) -> dict[int, int]:  # fixed 3-character columns, blanks allowed
        row, hours = lines[name], lines["FHR"]
        return {int(hours[i : i + 3]): int(row[i : i + 3])
                for i in range(5, len(hours), 3)
                if hours[i : i + 3].strip() and row[i : i + 3].strip()}

    january = datetime(run.year, 1, 1, 12, tzinfo=ZoneInfo(tz))
    standard = january.utcoffset()
    out: dict[date, dict[str, float]] = {}
    for h, temp in cells("TMP").items():
        day = (run + timedelta(hours=h) + standard).date()
        slot = out.setdefault(day, {})
        slot["t3h_max"] = max(temp, slot.get("t3h_max", -999))
    for h, high in cells("TXN").items():
        valid = run + timedelta(hours=h)
        if valid.hour == 0:
            out.setdefault((valid - timedelta(days=1)).date(), {})["txn"] = high
    complete = {d: v for d, v in sorted(out.items()) if len(v) == 2}
    return dict(list(complete.items())[:max_days])


class NbmArchive:
    """Reads single stations out of NBM text bulletins with byte-range requests."""

    def __init__(self, session: requests.Session | None = None, window: int = 24_000) -> None:
        if session is None:
            session = requests.Session()
            retry = Retry(total=6, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504))
            session.mount("https://", HTTPAdapter(pool_maxsize=64, max_retries=retry))
        self.session = session
        self.window = window
        self._last_offset: dict[tuple[str, str, int], int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def url(day: date, cycle: int, product: str = "nbp") -> str:
        return f"{BUCKET}/blend.{day:%Y%m%d}/{cycle:02d}/text/blend_{product}tx.t{cycle:02d}z"

    def _range(self, url: str, start: int) -> tuple[bytes, int, datetime] | None:
        """(bytes, file size, upload time) or None if the file does not exist."""
        r = self.session.get(
            url, headers={"Range": f"bytes={start}-{start + self.window - 1}"}, timeout=60
        )
        if r.status_code in (403, 404):
            return None
        if r.status_code == 416:  # past the end: a few archived files are truncated
            m = re.search(r"<ActualObjectSize>(\d+)<", r.text)
            size = int(m[1]) if m else 0
            return b"", size, datetime.max.replace(tzinfo=timezone.utc)
        r.raise_for_status()
        size = int(r.headers["Content-Range"].split("/")[1])
        return r.content, size, parsedate_to_datetime(r.headers["Last-Modified"])

    def block(
        self, station: str, day: date, cycle: int, product: str = "nbp"
    ) -> tuple[str, datetime] | None:
        """Raw text of one station's block and its upload time."""
        url, sid = self.url(day, cycle, product), station.encode()
        key = (product, station, cycle)
        with self._lock:
            guess = self._last_offset.get(key)
        lo, hi = 0, None
        pos = max(0, guess - self.window // 3) if guess is not None else 0
        for _ in range(40):
            got = self._range(url, pos)
            if got is None:
                return None
            data, size, uploaded = got
            hi = size if hi is None else hi
            if size == 0:
                return None
            heads = [(m[1], pos + m.start()) for m in _HEADER.finditer(data)]
            for i, (name, off) in enumerate(heads):
                if name != sid:
                    continue
                end = heads[i + 1][1] - pos if i + 1 < len(heads) else None
                text = data[off - pos : end].decode("ascii", "replace")
                if end is None and _LAST_ROW[product] not in text.rsplit("\n", 1)[0]:
                    if pos == off:
                        return None  # the file itself ends mid-block
                    pos = off  # block cut by the window: re-read from its start
                    break
                with self._lock:
                    self._last_offset[key] = off
                return text, uploaded
            else:
                # Ids sort bytewise, digits first; step towards the station.
                if not heads:
                    hi = min(hi, pos) if not data else hi
                    lo = lo if not data else pos + len(data) // 2
                elif heads[0][0] > sid:
                    hi = pos
                elif heads[-1][0] < sid:
                    lo = heads[-1][1]
                else:
                    return None  # neighbours present, station absent
                if hi - lo < 2_000:
                    return None
                pos = max(0, (lo + hi) // 2 - self.window // 2)
                if pos <= lo and lo:
                    pos = lo
        return None

    def forecasts(self, station: str, tz: str, day: date, cycle: int) -> list[dict]:
        """One record per target day, NBS columns included (None if unavailable)."""
        got = self.block(station, day, cycle)
        if got is None:
            return []
        records = [asdict(f) for f in parse_block(*got)]
        nbs = self.block(station, day, cycle, "nbs")
        extra: dict[date, dict[str, float]] = {}
        if nbs is not None:
            try:
                extra = parse_nbs_block(nbs[0], tz)
            except ValueError as exc:
                log.warning("skipping NBS: %s", exc)
        for r in records:
            r.update({"txn": None, "t3h_max": None, **extra.get(r["target_date"], {})})
            if extra:  # usable only once both files were up
                r["available_at"] = max(r["available_at"], nbs[1])
        return records
