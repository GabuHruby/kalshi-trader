"""Settlement stations of Kalshi's daily high-temperature series.

``nbm`` is the station id in NOAA's National Blend of Models text bulletins and
``ghcn`` the id in NOAA's GHCN-Daily archive of observed highs. Check a station
against the market's own rules before adding it: the airport matters
(Chicago settles on Midway, not O'Hare).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Station:
    series: str
    city: str
    nbm: str
    ghcn: str
    tz: str


STATIONS = [
    Station("KXHIGHNY", "New York (Central Park)", "KNYC", "USW00094728", "America/New_York"),
    Station("KXHIGHCHI", "Chicago (Midway)", "KMDW", "USW00014819", "America/Chicago"),
    Station("KXHIGHMIA", "Miami", "KMIA", "USW00012839", "America/New_York"),
    Station("KXHIGHAUS", "Austin (Bergstrom)", "KAUS", "USW00013904", "America/Chicago"),
    Station("KXHIGHLAX", "Los Angeles (LAX)", "KLAX", "USW00023174", "America/Los_Angeles"),
    Station("KXHIGHDEN", "Denver (DEN)", "KDEN", "USW00003017", "America/Denver"),
    Station("KXHIGHPHIL", "Philadelphia (PHL)", "KPHL", "USW00013739", "America/New_York"),
]
BY_SERIES = {s.series: s for s in STATIONS}
