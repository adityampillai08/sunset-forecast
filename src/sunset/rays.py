"""Ray sampling for weather feature extraction.

This module implements the core geometry for sampling forecast fields along
rays extending from the camera toward the sunset azimuth.

The sampling pattern:
- Central ray at sunset azimuth
- Additional rays at ±15° and ±30° from center (5 rays total)
- Sample points every 50 km up to 700 km (14 points per ray)
- At each point, sample 3 cloud layers (low, middle, high) + total cloud
- Total: 5 rays × 14 distances × 4 variables = 280 features
- Plus summary features (means, mins, maxes by layer/distance)

Uses pyproj/geographiclib for geodesic destination calculations.

For HRRR/GFS GRIB data with 2D lat/lon coordinates, uses nearest-neighbor
or bilinear interpolation via scipy.

EXPERIMENTAL: not validated against an independent read of the GRIB data;
nearest-neighbour sampling can snap to grid edges for long rays.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
from pyproj import Geod
from scipy.interpolate import RegularGridInterpolator

from sunset.sun import calculate_sunset_time, calculate_solar_azimuth
from sunset.windows import SunsetWindow

logger = logging.getLogger(__name__)

# WGS84 ellipsoid for geodesic calculations
GEOD = Geod(ellps="WGS84")

# Default sampling configuration
DEFAULT_RAY_BEARINGS_OFFSET = [0, -15, 15, -30, 30]  # Degrees from sunset azimuth
DEFAULT_SAMPLE_DISTANCES_KM = np.arange(50, 750, 50)  # 50, 100, ..., 700 km
DEFAULT_CLOUD_LAYERS = ["LCDC", "MCDC", "HCDC", "TCDC"]  # Low, Mid, High, Total


def _build_interpolator_from_2d_latlon(da, values):
    """Build an interpolator from 2D lat/lon coordinates.

    HRRR and GFS grids have 2D lat/lon coordinates, not 1D.
    This creates an interpolator that can handle 2D geographic coordinates.

    Args:
        da: xarray DataArray with latitude/longitude coords (may be 2D)
        values: 2D array of data values

    Returns:
        Callable that takes (lat, lon) and returns interpolated value
    """
    lat_2d = da.coords['latitude'].values
    lon_2d = da.coords['longitude'].values

    # Convert lon from 0-360 to -180 to 180 if needed for consistency
    if lon_2d.min() > 180:
        lon_2d = np.where(lon_2d > 180, lon_2d - 360, lon_2d)

    # Create meshgrid indices
    ny, nx = values.shape
    y_idx, x_idx = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')

    # Create separate interpolators for lat and lon
    # First, find the 1D unique coordinate values (for bilinear interpolation)
    # Since the grid can be rotated, we use nearest-neighbor on the 2D array

    def interpolate_2d(lat_point, lon_point):
        """Interpolate using nearest-neighbor on 2D lat/lon grid."""
        # Compute distance from point to all grid points
        dist_sq = (lat_2d - lat_point)**2 + (lon_2d - lon_point)**2

        # Find nearest grid point
        min_idx = np.unravel_index(np.argmin(dist_sq), dist_sq.shape)

        return values[min_idx]

    return interpolate_2d


def _sample_at_point(da, lat: float, lon: float) -> float:
    """Sample a DataArray at a geographic point.

    Handles both 1D and 2D latitude/longitude coordinate grids.

    Args:
        da: xarray DataArray with lat/lon coordinates
        lat: Latitude in degrees
        lon: Longitude in degrees (-180 to 180)

    Returns:
        Interpolated value at the point, or NaN if outside bounds
    """
    # Convert lon to match data format (0-360 or -180 to 180)
    # Check what format the data uses
    lon_coords = da.coords.get('longitude', None)
    if lon_coords is not None:
        lon_min = float(lon_coords.values.min())
        if lon_min > 180:
            # Data uses 0-360 format
            if lon < 0:
                lon = lon + 360
        else:
            # Data uses -180 to 180 format
            if lon > 180:
                lon = lon - 360

    # Get the coordinate dimensions
    dims = da.dims
    lat_dim = None
    lon_dim = None
    for d in dims:
        if d in ['latitude', 'lat', 'y']:
            lat_dim = d
        if d in ['longitude', 'lon', 'x']:
            lon_dim = d

    if lat_dim is None or lon_dim is None:
        logger.warning(f"Could not find lat/lon dims in {da.dims}")
        return np.nan

    # Check if coordinates are 1D or 2D
    lat_size = len(da.coords[lat_dim].vals if hasattr(da.coords[lat_dim], 'vals') else da.coords[lat_dim])
    lon_size = len(da.coords[lon_dim].vals if hasattr(da.coords[lon_dim], 'vals') else da.coords[lon_dim])

    # Try direct interpolation with xarray (works for 1D coords)
    try:
        # Check if we have 1D coordinates
        lat_coord = da.coords[lat_dim].values
        lon_coord = da.coords[lon_dim].values

        if np.isscalar(lat_coord) or np.isscalar(lon_coord):
            raise ValueError("Scalar coordinates")

        # Check if coords are 1D
        if lat_coord.ndim == 1 and lon_coord.ndim == 1:
            interp = da.interp({lat_dim: lat, lon_dim: lon}, method='linear')
            return float(interp.item())
    except Exception:
        pass

    # Fall back to 2D interpolation
    try:
        from scipy.interpolate import interpn

        lat_2d = da.coords['latitude'].values
        lon_2d = da.coords['longitude'].values

        if lat_2d.ndim != 2 or lon_2d.ndim != 2:
            raise ValueError("Expected 2D coordinates")

        # Create a regular grid approximation using unique lat/lon values
        # This works for approximately regular grids
        unique_lats = np.unique(lat_2d)
        unique_lons = np.unique(lon_2d)

        # Build interpolator using 2D values directly
        values = da.values

        # For rotated grids, find nearest neighbor
        dist_sq = (lat_2d - lat)**2 + (lon_2d - lon)**2

        if np.all(np.isfinite(dist_sq)):
            min_idx = np.unravel_index(np.argmin(dist_sq), dist_sq.shape)
            return float(values[min_idx])

    except Exception as e:
        logger.debug(f"Interpolation failed for ({lat}, {lon}): {e}")

    return np.nan


@dataclass
class RaySamplePoint:
    """A single sample point along a ray."""
    ray_index: int           # 0 = center, 1 = -15°, 2 = +15°, 3 = -30°, 4 = +30°
    bearing_offset: float    # Degrees from sunset azimuth
    distance_km: float       # Distance from camera
    latitude: float          # Sample point latitude
    longitude: float         # Sample point longitude
    bearing: float           # Absolute bearing from camera


@dataclass
class RaySamplingConfig:
    """Configuration for ray sampling."""
    ray_bearing_offsets: list[float] = None
    sample_distances_km: np.ndarray = None
    cloud_layers: list[str] = None

    def __post_init__(self):
        if self.ray_bearing_offsets is None:
            self.ray_bearing_offsets = DEFAULT_RAY_BEARINGS_OFFSET
        if self.sample_distances_km is None:
            self.sample_distances_km = DEFAULT_SAMPLE_DISTANCES_KM
        if self.cloud_layers is None:
            self.cloud_layers = DEFAULT_CLOUD_LAYERS


def compute_ray_sample_points(
    lat: float,
    lon: float,
    sunset_azimuth: float,
    config: Optional[RaySamplingConfig] = None,
) -> list[RaySamplePoint]:
    """Compute all sample points along rays from camera toward sunset.

    Args:
        lat: Camera latitude
        lon: Camera longitude
        sunset_azimuth: Sunset azimuth in degrees (0-360)
        config: Sampling configuration

    Returns:
        List of RaySamplePoint objects
    """
    if config is None:
        config = RaySamplingConfig()

    points = []

    for ray_idx, bearing_offset in enumerate(config.ray_bearing_offsets):
        absolute_bearing = (sunset_azimuth + bearing_offset) % 360

        for dist_km in config.sample_distances_km:
            # Convert km to meters for pyproj
            dist_m = dist_km * 1000

            # Calculate destination point using geodesic
            # fwd returns (lon2, lat2, back_azimuth)
            lon2, lat2, _ = GEOD.fwd(lon, lat, absolute_bearing, dist_m)

            points.append(RaySamplePoint(
                ray_index=ray_idx,
                bearing_offset=bearing_offset,
                distance_km=dist_km,
                latitude=lat2,
                longitude=lon2,
                bearing=absolute_bearing,
            ))

    return points


def compute_ray_sample_points_for_window(
    lat: float,
    lon: float,
    window: SunsetWindow,
    config: Optional[RaySamplingConfig] = None,
) -> list[RaySamplePoint]:
    """Compute sample points for a sunset window.

    Uses the sunset azimuth from the window.

    Args:
        lat: Camera latitude
        lon: Camera longitude
        window: SunsetWindow with sunset_azimuth
        config: Sampling configuration

    Returns:
        List of RaySamplePoint objects
    """
    return compute_ray_sample_points(lat, lon, window.sunset_azimuth, config)


@dataclass
class RayFeatures:
    """Extracted features from ray sampling for one site/date/lead."""
    site_id: str
    date: datetime
    lead_hours: int

    # Raw sampled values: [n_rays, n_distances, n_layers]
    # Stored as flat dict for Parquet compatibility
    ray_cloud_values: dict  # Key: f"ray{r}_dist{d}_layer{l}" -> value

    # Summary features
    summary_features: dict

    # Metadata
    n_rays: int
    n_distances: int
    n_layers: int
    sunset_azimuth: float
    config: RaySamplingConfig

    def to_dict(self) -> dict:
        """Convert to flat dictionary for DataFrame storage."""
        d = {
            "site_id": self.site_id,
            "date": self.date.isoformat() if isinstance(self.date, datetime) else self.date,
            "lead_hours": self.lead_hours,
            "n_rays": self.n_rays,
            "n_distances": self.n_distances,
            "n_layers": self.n_layers,
            "sunset_azimuth": self.sunset_azimuth,
        }
        # Add raw ray values
        d.update(self.ray_cloud_values)
        # Add summary features
        d.update(self.summary_features)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RayFeatures":
        """Reconstruct from dictionary."""
        # Extract known fields
        site_id = d.pop("site_id")
        date_val = d.pop("date")
        lead_hours = d.pop("lead_hours")
        n_rays = d.pop("n_rays")
        n_distances = d.pop("n_distances")
        n_layers = d.pop("n_layers")
        sunset_azimuth = d.pop("sunset_azimuth")

        # Separate ray values and summary features
        ray_values = {}
        summary = {}
        for k, v in d.items():
            if k.startswith("ray") and "_dist" in k and "_layer" in k:
                ray_values[k] = v
            else:
                summary[k] = v

        # Reconstruct config (simplified)
        config = RaySamplingConfig()

        return cls(
            site_id=site_id,
            date=date_val,
            lead_hours=lead_hours,
            ray_cloud_values=ray_values,
            summary_features=summary,
            n_rays=n_rays,
            n_distances=n_distances,
            n_layers=n_layers,
            sunset_azimuth=sunset_azimuth,
            config=config,
        )


def build_summary_features(
    ray_values: np.ndarray,  # Shape: (n_rays, n_distances, n_layers)
    layer_names: list[str],
    distance_km: np.ndarray,
) -> dict:
    """Build summary features from ray-sampled cloud data.

    Args:
        ray_values: Cloud fraction values [n_rays, n_distances, n_layers]
        layer_names: Names of cloud layers (e.g., ["LCDC", "MCDC", "HCDC", "TCDC"])
        distance_km: Distance array

    Returns:
        Dictionary of summary features
    """
    features = {}
    n_rays, n_distances, n_layers = ray_values.shape

    # Overall statistics per layer
    for layer_idx, layer_name in enumerate(layer_names):
        layer_data = ray_values[:, :, layer_idx]

        # Global stats
        features[f"{layer_name}_mean_all"] = float(np.nanmean(layer_data))
        features[f"{layer_name}_std_all"] = float(np.nanstd(layer_data))
        features[f"{layer_name}_min_all"] = float(np.nanmin(layer_data))
        features[f"{layer_name}_max_all"] = float(np.nanmax(layer_data))

        # Center ray (ray 0) stats
        center_data = layer_data[0, :]
        features[f"{layer_name}_center_mean"] = float(np.nanmean(center_data))
        features[f"{layer_name}_center_min"] = float(np.nanmin(center_data))
        features[f"{layer_name}_center_max"] = float(np.nanmax(center_data))

        # Near range (0-200 km) on center ray
        near_mask = distance_km <= 200
        if np.any(near_mask):
            near_data = center_data[near_mask]
            features[f"{layer_name}_center_near_mean"] = float(np.nanmean(near_data))
            features[f"{layer_name}_center_near_min"] = float(np.nanmin(near_data))

        # Mid range (200-400 km) on center ray
        mid_mask = (distance_km > 200) & (distance_km <= 400)
        if np.any(mid_mask):
            mid_data = center_data[mid_mask]
            features[f"{layer_name}_center_mid_mean"] = float(np.nanmean(mid_data))
            features[f"{layer_name}_center_mid_min"] = float(np.nanmin(mid_data))

        # Far range (400-700 km) on center ray
        far_mask = distance_km > 400
        if np.any(far_mask):
            far_data = center_data[far_mask]
            features[f"{layer_name}_center_far_mean"] = float(np.nanmean(far_data))

        # Clear path: minimum cloud along center ray (low cloud especially important)
        features[f"{layer_name}_center_path_clear"] = float(np.nanmin(center_data))

        # Gradient along center ray (cloud change with distance)
        if n_distances > 1:
            grad = np.gradient(center_data, distance_km)
            features[f"{layer_name}_center_grad_mean"] = float(np.nanmean(np.abs(grad)))
            features[f"{layer_name}_center_grad_max"] = float(np.nanmax(np.abs(grad)))

    # Cross-ray statistics (variability across bearings at same distance)
    for layer_idx, layer_name in enumerate(layer_names):
        layer_data = ray_values[:, :, layer_idx]

        # At each distance, compute stats across rays
        for dist_idx, dist in enumerate(distance_km):
            cross_section = layer_data[:, dist_idx]
            features[f"{layer_name}_crossray_dist{dist:.0f}_mean"] = float(np.nanmean(cross_section))
            features[f"{layer_name}_crossray_dist{dist:.0f}_std"] = float(np.nanstd(cross_section))
            features[f"{layer_name}_crossray_dist{dist:.0f}_range"] = float(np.nanmax(cross_section) - np.nanmin(cross_section))

    # Cloud layer interactions
    # High cloud with low cloud clear beneath (good for sunset)
    if "HCDC" in layer_names and "LCDC" in layer_names:
        h_idx = layer_names.index("HCDC")
        l_idx = layer_names.index("LCDC")
        h_center = ray_values[0, :, h_idx]
        l_center = ray_values[0, :, l_idx]

        # High cloud where low cloud is minimal (clear path to high cloud)
        # Weight high cloud by (1 - low cloud)
        clear_path_high = h_center * (1 - l_center)
        features["HCDC_clear_path_weighted"] = float(np.nanmax(clear_path_high))
        features["HCDC_clear_path_mean"] = float(np.nanmean(clear_path_high))

    # Total cloud vs layer decomposition
    if "TCDC" in layer_names:
        t_idx = layer_names.index("TCDC")
        t_center = ray_values[0, :, t_idx]
        features["TCDC_center_mean"] = float(np.nanmean(t_center))
        features["TCDC_center_min"] = float(np.nanmin(t_center))

    return features


def extract_ray_features_from_forecast(
    site_id: str,
    lat: float,
    lon: float,
    sunset_azimuth: float,
    forecast_data: dict,  # {layer_name: xarray.DataArray with dims (lat, lon)}
    valid_time: datetime,
    lead_hours: int,
    config: Optional[RaySamplingConfig] = None,
) -> RayFeatures:
    """Extract ray features from forecast data arrays.

    Args:
        site_id: Site identifier
        lat: Site latitude
        lon: Site longitude
        sunset_azimuth: Sunset azimuth in degrees
        forecast_data: Dict mapping layer names to xarray DataArrays
                       Each DataArray should have dims (latitude, longitude) or (y, x)
        valid_time: Forecast valid time (sunset time)
        lead_hours: Lead time in hours
        config: Sampling configuration

    Returns:
        RayFeatures object with raw and summary features
    """
    if config is None:
        config = RaySamplingConfig()

    # Compute sample points
    points = compute_ray_sample_points(lat, lon, sunset_azimuth, config)
    n_rays = len(config.ray_bearing_offsets)
    n_distances = len(config.sample_distances_km)
    n_layers = len(config.cloud_layers)

    # Initialize array for sampled values
    ray_values = np.full((n_rays, n_distances, n_layers), np.nan)

    # Sample each layer at each point
    for layer_idx, layer_name in enumerate(config.cloud_layers):
        if layer_name not in forecast_data:
            logger.warning(f"Layer {layer_name} not in forecast data")
            continue

        da = forecast_data[layer_name]

        # Interpolate at each sample point
        for point in points:
            try:
                # Use the new 2D-capable interpolation function
                interp_val = _sample_at_point(da, point.latitude, point.longitude)

                if not np.isnan(interp_val):
                    ray_values[point.ray_index,
                              np.where(config.sample_distances_km == point.distance_km)[0][0],
                              layer_idx] = float(interp_val)

            except Exception as e:
                logger.debug(f"Interpolation failed for {layer_name} at "
                           f"({point.latitude:.4f}, {point.longitude:.4f}): {e}")

    # Build flat dictionary of raw values
    ray_dict = {}
    for ray_idx in range(n_rays):
        for dist_idx, dist_km in enumerate(config.sample_distances_km):
            for layer_idx, layer_name in enumerate(config.cloud_layers):
                key = f"ray{ray_idx}_dist{dist_km:.0f}_layer{layer_name}"
                ray_dict[key] = ray_values[ray_idx, dist_idx, layer_idx]

    # Build summary features
    summary = build_summary_features(
        ray_values, config.cloud_layers, config.sample_distances_km
    )

    return RayFeatures(
        site_id=site_id,
        date=valid_time,
        lead_hours=lead_hours,
        ray_cloud_values=ray_dict,
        summary_features=summary,
        n_rays=n_rays,
        n_distances=n_distances,
        n_layers=n_layers,
        sunset_azimuth=sunset_azimuth,
        config=config,
    )


def get_forecast_valid_time(
    sunset_time: datetime,
    lead_hours: int,
    model_run_hour: Optional[int] = None,
) -> datetime:
    """Calculate the forecast valid time for a given lead.

    For HRRR (hourly runs): valid_time = sunset_time rounded to nearest hour
    For GFS (6-hourly runs): valid_time = sunset_time rounded to nearest 6 hours

    Args:
        sunset_time: Local sunset time (timezone-aware)
        lead_hours: Lead time in hours
        model_run_hour: Specific model run hour to use (if None, compute from lead)

    Returns:
        Forecast valid time in UTC
    """
    from zoneinfo import ZoneInfo

    # Convert sunset to UTC
    sunset_utc = sunset_time.astimezone(ZoneInfo("UTC"))

    if lead_hours <= 18:  # HRRR domain
        # HRRR runs hourly, forecast hours are 1-18 (or 48 for extended)
        # Round sunset to nearest hour for valid time
        valid_hour = sunset_utc.replace(minute=0, second=0, microsecond=0)
        if sunset_utc.minute >= 30:
            # Handle midnight rollover
            if valid_hour.hour == 23:
                valid_hour = valid_hour.replace(hour=0, day=valid_hour.day + 1)
            else:
                valid_hour = valid_hour.replace(hour=valid_hour.hour + 1)
    else:  # GFS domain
        # GFS runs 4x daily (00, 06, 12, 18 UTC), forecast hours multiple of 3 or 6
        # Round to nearest 6-hour boundary
        hour = sunset_utc.hour
        rounded_hour = round(hour / 6) * 6
        if rounded_hour == 24:
            rounded_hour = 0
            valid_hour = sunset_utc.replace(hour=rounded_hour, minute=0, second=0, microsecond=0)
            valid_hour = valid_hour.replace(day=valid_hour.day + 1)
        else:
            valid_hour = sunset_utc.replace(hour=rounded_hour, minute=0, second=0, microsecond=0)

    return valid_hour


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test ray sampling
    lat, lon = 39.7392, -104.9903  # Denver
    sunset_az = 298.5

    points = compute_ray_sample_points(lat, lon, sunset_az)
    print(f"Generated {len(points)} sample points")
    print(f"Rays: 5 (offsets: 0, ±15, ±30)")
    print(f"Distances: {len(DEFAULT_SAMPLE_DISTANCES_KM)} (50-700 km)")
    print(f"First few points:")
    for p in points[:5]:
        print(f"  Ray {p.ray_index} (offset {p.bearing_offset:+.0f}°), "
              f"{p.distance_km:.0f} km: ({p.latitude:.4f}, {p.longitude:.4f})")