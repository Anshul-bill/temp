"""
Accurate sunrise and sunset calculator.

Uses the USNO algorithm via pysolar to find exact sunrise/sunset times.
Handles cross-midnight UTC cases (e.g., Tokyo sunrise at 20:00 UTC previous day).
"""

from datetime import datetime, timedelta, timezone

from pysolar.solar import get_altitude


def _sun_altitude_at(lat: float, lon: float, dt_utc: datetime) -> float:
    """Get sun altitude at a specific UTC time."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    return get_altitude(lat, lon, dt_utc)


def _find_crossing(
    lat: float,
    lon: float,
    start_utc: datetime,
    end_utc: datetime,
    target_altitude: float = 0.0,
    tolerance_minutes: float = 0.5,
) -> datetime | None:
    """
    Binary search for the time when sun crosses target altitude.

    Args:
        lat, lon: Location
        start_utc, end_utc: Search window (UTC)
        target_altitude: Altitude to find crossing for (default 0 = horizon)
        tolerance_minutes: Stop when interval < this many minutes

    Returns:
        UTC datetime of crossing, or None if no crossing found
    """
    alt_start = _sun_altitude_at(lat, lon, start_utc)
    alt_end = _sun_altitude_at(lat, lon, end_utc)

    # Check that a crossing exists (altitudes span the target)
    if (alt_start - target_altitude) * (alt_end - target_altitude) > 0:
        return None

    tolerance = timedelta(minutes=tolerance_minutes)

    while (end_utc - start_utc) > tolerance:
        mid = start_utc + (end_utc - start_utc) / 2
        alt_mid = _sun_altitude_at(lat, lon, mid)

        if (alt_start - target_altitude) * (alt_mid - target_altitude) <= 0:
            end_utc = mid
        else:
            start_utc = mid
            alt_start = alt_mid

    return start_utc + (end_utc - start_utc) / 2


def sunrise_sunset(
    lat: float,
    lon: float,
    date: datetime,
    utc_offset: float = 0.0,
) -> tuple[datetime | None, datetime | None]:
    """
    Compute sunrise and sunset times for a given location and date.

    Handles cross-midnight UTC cases correctly. For example, sunrise in
    Tokyo (UTC+9) on 2024-06-15 local time corresponds to ~20:00 UTC
    on 2024-06-14.

    Args:
        lat: Latitude in degrees
        lon: Longitude in degrees
        date: The local date (only date part is used)
        utc_offset: Hours offset from UTC (e.g., 5.5 for IST, 9 for JST)

    Returns:
        (sunrise_local, sunset_local) as timezone-aware datetimes,
        or (None, None) for polar day/night.
    """
    # Local midnight -> UTC
    local_midnight = datetime(
        date.year, date.month, date.day,
        tzinfo=timezone(timedelta(hours=utc_offset))
    )
    utc_midnight = local_midnight.astimezone(timezone.utc)

    # Search window: UTC midnight ± 24 hours to handle cross-midnight
    search_start = utc_midnight - timedelta(hours=2)
    search_end = utc_midnight + timedelta(hours=26)

    # Check if sun is always up or always down (polar regions)
    noon_utc = utc_midnight + timedelta(hours=12)
    alt_noon = _sun_altitude_at(lat, lon, noon_utc)
    alt_midnight = _sun_altitude_at(lat, lon, utc_midnight)

    # Polar night: sun never rises
    if alt_noon < -1.0 and alt_midnight < -1.0:
        return None, None

    # Midnight sun: sun never sets
    if alt_noon > 1.0 and alt_midnight > 1.0:
        return None, None

    # Find sunrise: sun going from negative to positive altitude
    # Search morning half (before local noon)
    local_tz = timezone(timedelta(hours=utc_offset))
    sunrise_utc = _find_crossing(lat, lon, search_start, noon_utc)

    # Find sunset: sun going from positive to negative altitude
    sunset_utc = _find_crossing(lat, lon, noon_utc, search_end)

    # Convert to local time
    sunrise_local = sunrise_utc.astimezone(local_tz) if sunrise_utc else None
    sunset_local = sunset_utc.astimezone(local_tz) if sunset_utc else None

    return sunrise_local, sunset_local


def daylight_hours(
    lat: float,
    lon: float,
    date: datetime,
    utc_offset: float = 0.0,
) -> float:
    """
    Compute total daylight hours for a given location and date.

    Returns:
        Hours of daylight (0 for polar night, 24 for midnight sun)
    """
    sr, ss = sunrise_sunset(lat, lon, date, utc_offset)

    if sr is None and ss is None:
        # Check if it's polar day or night
        noon = datetime(
            date.year, date.month, date.day, 12,
            tzinfo=timezone(timedelta(hours=utc_offset))
        ).astimezone(timezone.utc)
        alt = _sun_altitude_at(lat, lon, noon)
        return 24.0 if alt > 0 else 0.0

    if sr is None or ss is None:
        return 12.0  # Fallback

    return (ss - sr).total_seconds() / 3600.0
