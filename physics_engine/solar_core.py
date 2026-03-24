"""
Solar position and clear-sky irradiance calculations.

Wraps pysolar for sun position (USNO algorithm, ±0.0003° accuracy)
and implements the Hottel clear-sky DNI model.
"""

import math
from datetime import datetime, timezone

from pysolar.solar import get_altitude, get_azimuth


def sun_position(lat: float, lon: float, dt_utc: datetime) -> tuple[float, float]:
    """
    Compute sun altitude and azimuth for a given location and UTC time.

    Args:
        lat: Latitude in degrees (-90 to 90)
        lon: Longitude in degrees (-180 to 180)
        dt_utc: Datetime in UTC (must be timezone-aware or naive treated as UTC)

    Returns:
        (altitude_deg, azimuth_deg) where:
        - altitude: degrees above horizon (negative = below horizon)
        - azimuth: degrees clockwise from North (0=N, 90=E, 180=S, 270=W)
    """
    # Ensure timezone-aware UTC
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    altitude = get_altitude(lat, lon, dt_utc)
    # pysolar azimuth: 0=N, positive=E (clockwise)
    azimuth = get_azimuth(lat, lon, dt_utc)
    # Normalize azimuth to [0, 360)
    azimuth = azimuth % 360

    return float(altitude), float(azimuth)


def clear_sky_dni(sun_altitude_deg: float, site_altitude_m: float = 0.0) -> float:
    """
    Estimate clear-sky Direct Normal Irradiance using the Hottel model.

    Based on: Hottel, H.C. (1976). "A simple model for estimating the
    transmittance of direct solar radiation through clear atmospheres."
    Solar Energy, 18(2), 129-134.

    Args:
        sun_altitude_deg: Sun altitude in degrees above horizon
        site_altitude_m: Site elevation above sea level in meters

    Returns:
        Clear-sky DNI in W/m² (0 if sun below horizon)
    """
    if sun_altitude_deg <= 0:
        return 0.0

    # Solar constant
    I0 = 1361.0  # W/m² (updated value)

    # Altitude correction factor (km)
    A = site_altitude_m / 1000.0

    # Hottel transmittance coefficients for tropical climate (generic)
    # Adjusted for altitude
    a0 = 0.4237 - 0.00821 * (6.0 - A) ** 2
    a1 = 0.5055 + 0.00595 * (6.5 - A) ** 2
    k = 0.2711 + 0.01858 * (2.5 - A) ** 2

    # Air mass (Kasten & Young, 1989)
    zenith_deg = 90.0 - sun_altitude_deg
    zenith_rad = math.radians(zenith_deg)

    if zenith_deg >= 90:
        return 0.0

    air_mass = 1.0 / (math.cos(zenith_rad) + 0.50572 * (96.07995 - zenith_deg) ** -1.6364)

    # Transmittance
    tau = a0 + a1 * math.exp(-k * air_mass)

    # DNI on surface perpendicular to sun
    dni = I0 * tau

    return max(0.0, dni)


def air_mass(sun_altitude_deg: float) -> float:
    """
    Compute optical air mass using Kasten & Young (1989) formula.

    Args:
        sun_altitude_deg: Sun altitude in degrees above horizon

    Returns:
        Air mass (1.0 at zenith, ~38 at horizon, 0 if sun below horizon)
    """
    if sun_altitude_deg <= 0:
        return 0.0

    zenith_deg = 90.0 - sun_altitude_deg
    if zenith_deg >= 90:
        return 0.0

    zenith_rad = math.radians(zenith_deg)
    am = 1.0 / (math.cos(zenith_rad) + 0.50572 * (96.07995 - zenith_deg) ** -1.6364)
    return max(1.0, am)


def optimal_tilt(sun_altitude_deg: float) -> float:
    """
    Compute optimal panel tilt angle for maximum DNI capture.

    For a single-axis tracker, optimal tilt = 90 - sun_altitude
    (panel perpendicular to sun rays).

    Args:
        sun_altitude_deg: Sun altitude in degrees

    Returns:
        Optimal tilt in degrees from horizontal (0=flat, 90=vertical)
    """
    if sun_altitude_deg <= 0:
        return 0.0
    return max(0.0, min(90.0, 90.0 - sun_altitude_deg))


def optimal_azimuth(sun_azimuth_deg: float) -> float:
    """
    Compute optimal panel azimuth for maximum DNI capture.

    Panel should face directly toward the sun.

    Args:
        sun_azimuth_deg: Sun azimuth in degrees from North

    Returns:
        Optimal panel azimuth in degrees from North
    """
    return sun_azimuth_deg % 360


def compute_incidence_angle(
    sun_alt_deg: float,
    sun_az_deg: float,
    panel_tilt_deg: float,
    panel_az_deg: float,
) -> float:
    """
    Compute angle of incidence between sun rays and panel normal.

    Args:
        sun_alt_deg: Sun altitude in degrees
        sun_az_deg: Sun azimuth in degrees from North
        panel_tilt_deg: Panel tilt from horizontal in degrees
        panel_az_deg: Panel azimuth from North in degrees

    Returns:
        Incidence angle in degrees (0 = sun perpendicular to panel)
    """
    if sun_alt_deg <= 0:
        return 90.0

    # Convert to radians
    sun_alt = math.radians(sun_alt_deg)
    sun_az = math.radians(sun_az_deg)
    tilt = math.radians(panel_tilt_deg)
    panel_az = math.radians(panel_az_deg)

    # Cosine of incidence angle
    cos_theta = (
        math.sin(sun_alt) * math.cos(tilt)
        + math.cos(sun_alt) * math.sin(tilt) * math.cos(sun_az - panel_az)
    )

    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))
