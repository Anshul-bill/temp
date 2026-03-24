"""
Obstacle and shadow geometry engine.

Loads shadow profiles from CSV files and computes shadow factors
based on sun position relative to obstacles.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Obstacle:
    """Represents a single obstacle that can cast shadows on the panel."""
    obstacle_id: str
    obstacle_name: str
    obstacle_type: str
    az_min_deg: float          # Minimum azimuth of shadow cone
    az_max_deg: float          # Maximum azimuth of shadow cone
    alt_blocking_deg: float    # Sun must be above this altitude to clear obstacle
    efficiency_penalty: float  # 0.0 to 1.0, fraction of light blocked
    source: str = "osm"


def load_shadow_profile(csv_path: str | Path) -> list[Obstacle]:
    """
    Load obstacle definitions from a shadow profile CSV.

    CSV format: obstacle_id, obstacle_name, obstacle_type,
                az_min_deg, az_max_deg, alt_blocking_deg,
                efficiency_penalty, source

    Args:
        csv_path: Path to shadow profile CSV file

    Returns:
        List of Obstacle objects
    """
    obstacles = []
    csv_path = Path(csv_path)

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            obstacles.append(Obstacle(
                obstacle_id=row["obstacle_id"],
                obstacle_name=row["obstacle_name"],
                obstacle_type=row["obstacle_type"],
                az_min_deg=float(row["az_min_deg"]),
                az_max_deg=float(row["az_max_deg"]),
                alt_blocking_deg=float(row["alt_blocking_deg"]),
                efficiency_penalty=float(row["efficiency_penalty"]),
                source=row.get("source", "osm"),
            ))

    return obstacles


def _azimuth_in_range(az: float, az_min: float, az_max: float) -> bool:
    """
    Check if azimuth falls within an obstacle's azimuth range.
    Handles wrap-around (e.g., az_min=350, az_max=10).
    """
    az = az % 360
    az_min = az_min % 360
    az_max = az_max % 360

    if az_min <= az_max:
        return az_min <= az <= az_max
    else:
        # Wraps around 0/360
        return az >= az_min or az <= az_max


def compute_shadow_factor(
    sun_altitude_deg: float,
    sun_azimuth_deg: float,
    obstacles: list[Obstacle],
) -> float:
    """
    Compute combined shadow factor for given sun position and obstacles.

    Shadow factor = 1.0 means fully lit, 0.0 means fully blocked.
    Multiple obstacles compound multiplicatively.

    Args:
        sun_altitude_deg: Sun altitude in degrees above horizon
        sun_azimuth_deg: Sun azimuth in degrees clockwise from North
        obstacles: List of Obstacle objects

    Returns:
        Shadow factor in [0.0, 1.0]
    """
    if sun_altitude_deg <= 0:
        return 0.0

    shadow_factor = 1.0

    for obs in obstacles:
        # Check if sun is within obstacle's azimuth range
        if not _azimuth_in_range(sun_azimuth_deg, obs.az_min_deg, obs.az_max_deg):
            continue

        # Check if sun altitude is below obstacle's blocking angle
        if sun_altitude_deg < obs.alt_blocking_deg:
            shadow_factor *= (1.0 - obs.efficiency_penalty)

    return max(0.0, min(1.0, shadow_factor))


def compute_blocking_angle(height_m: float, distance_m: float) -> float:
    """
    Compute the blocking angle of an obstacle.

    Args:
        height_m: Height of obstacle above panel level in meters
        distance_m: Horizontal distance from panel to obstacle in meters

    Returns:
        Blocking angle in degrees
    """
    if distance_m <= 0:
        return 90.0
    return math.degrees(math.atan(height_m / distance_m))


def compute_azimuth_span(
    building_width_m: float,
    distance_m: float,
    center_azimuth_deg: float,
) -> tuple[float, float]:
    """
    Compute the azimuth range that a building subtends from the panel.

    Args:
        building_width_m: Width of building face in meters
        distance_m: Distance from panel to building center in meters
        center_azimuth_deg: Azimuth from panel to building center in degrees

    Returns:
        (az_min_deg, az_max_deg) tuple
    """
    if distance_m <= 0:
        return (0.0, 360.0)

    half_angle = math.degrees(math.atan(building_width_m / (2.0 * distance_m)))
    az_min = (center_azimuth_deg - half_angle) % 360
    az_max = (center_azimuth_deg + half_angle) % 360

    return az_min, az_max
