#!/usr/bin/env python3
"""
Connect broken helical tubes using trajectory extrapolation.

This module provides functionality to:
- Detect potential connections between tube segments
- Extrapolate tube trajectories using polynomial fitting
- Merge connected tubes and resample them

@Builab 2025
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from typing import Dict, Any, Tuple, Optional, List

# Constants
DEFAULT_MAX_EXTRAPOLATION_STEPS = 50
INTEGRATION_STEP_DIVISOR = 50.0
MIN_POINTS_FOR_FITTING = 2


class TubeInfo:
    """Container for helical tube metadata and coordinates."""
    
    def __init__(
        self,
        tube_id: int,
        coords: np.ndarray,
        tomo_name: str = "Unknown",
        angpix: Optional[float] = None
    ):
        self.tube_id = tube_id
        self.coords = coords  # In Angstroms
        self.n_points = len(coords)
        self.tomo_name = tomo_name
        self.angpix = angpix
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format for backwards compatibility."""
        return {
            'tube_id': self.tube_id,
            'coords': self.coords,
            'n_points': self.n_points,
            'tomo_name': self.tomo_name,
            'angpix': self.angpix
        }

def extract_tube_info(
    df: pd.DataFrame,
    tube_id: int,
    angpix: float
) -> Optional[TubeInfo]:
    """
    Extract coordinates and metadata for a specific helical tube.
    
    Args:
        df: DataFrame containing particle data.
        tube_id: Unique tube identifier.
        angpix: Pixel size in Angstroms for coordinate conversion.
    
    Returns:
        TubeInfo object or None if tube has insufficient points.
    """
    tube_data = df[df['rlnHelicalTubeID'] == tube_id].copy()
    tube_data = tube_data.sort_index()
    
    # Convert coordinates from pixels to Angstroms
    coords = tube_data[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].values * angpix
    
    # Check for NaN or invalid values
    if np.any(np.isnan(coords)) or np.any(np.isinf(coords)):
        print(f"  Warning: Tube {tube_id} contains NaN or infinite coordinates. Skipping.")
        return None
    
    if len(coords) < MIN_POINTS_FOR_FITTING:
        return None
    
    # Extract metadata with safe defaults
    tomo_name = (
        tube_data['rlnTomoName'].iloc[0]
        if 'rlnTomoName' in tube_data.columns and not tube_data['rlnTomoName'].empty
        else "Unknown"
    )
    
    return TubeInfo(tube_id, coords, tomo_name, angpix)


def calculate_average_step_size(coords: np.ndarray, n_points: int) -> float:
    """
    Calculate average distance between consecutive points.
    
    Args:
        coords: Coordinate array (N x 3).
        n_points: Number of points to use from the end.
    
    Returns:
        Average step size in Angstroms.
    """
    seed_coords = coords[-n_points:]
    step_distances = np.linalg.norm(seed_coords[1:] - seed_coords[:-1], axis=1)
    
    if len(step_distances) == 0:
        # Fallback to last two points
        return np.linalg.norm(coords[-1] - coords[-2]) if len(coords) >= 2 else 0.0
    
    return np.mean(step_distances)


def extrapolate_trajectory(
    coords: np.ndarray,
    min_seed: int,
    dist_extrapolate: float,
    poly_order: int
) -> Optional[np.ndarray]:
    """
    Fit polynomial to seed points and extrapolate trajectory forward. Fix NaN error
    
    Args:
        coords: Coordinate array (N x 3) in Angstroms.
        min_seed: Number of points to use for polynomial fitting.
        dist_extrapolate: Total distance to extrapolate in Angstroms.
        poly_order: Polynomial order for fitting.
    
    Returns:
        Extrapolated coordinates (M x 3) or None if fitting fails.
    """
    n_points = len(coords)
    
    # Validate input
    if n_points < poly_order + 1 or min_seed < poly_order + 1:
        return None
    
    # Check for NaN values
    if np.any(np.isnan(coords)):
        return None
    
    # Calculate number of extrapolation steps
    avg_step = calculate_average_step_size(coords, min_seed)
    
    if avg_step <= 0:
        n_steps = 10  # Default fallback
    else:
        n_steps = max(1, int(np.ceil(dist_extrapolate / avg_step)))
    
    n_extrapolate = min(n_steps, DEFAULT_MAX_EXTRAPOLATION_STEPS)
    
    # Prepare fitting parameters
    seed_start_idx = n_points - min_seed
    t_fit = np.arange(seed_start_idx, n_points)
    t_extrapolate = np.arange(n_points, n_points + n_extrapolate)
    
    extrapolated_coords = np.zeros((n_extrapolate, 3))
    
    # Fit and extrapolate each dimension independently
    for dim in range(3):
        y_fit = coords[seed_start_idx:, dim]
        
        # Double-check lengths match (defensive programming)
        if len(t_fit) != len(y_fit):
            return None
        
        try:
            coeffs = np.polyfit(t_fit, y_fit, poly_order)
            extrapolated_coords[:, dim] = np.polyval(coeffs, t_extrapolate)
        except (np.linalg.LinAlgError, ValueError):
            return None
    
    return extrapolated_coords


def detect_trajectory_overlap(
    extrapolated_coords: Optional[np.ndarray],
    target_coords: np.ndarray,
    overlap_threshold: float
) -> Tuple[bool, float]:
    """
    Check if extrapolated trajectory overlaps with target segment.
    
    Args:
        extrapolated_coords: Extrapolated trajectory coordinates.
        target_coords: Target segment coordinates to check against.
        overlap_threshold: Maximum distance for overlap detection in Angstroms.
    
    Returns:
        Tuple of (overlap_detected, minimum_distance).
    """
    if extrapolated_coords is None or len(target_coords) == 0:
        return False, float('inf')
    
    # Compute pairwise distances between all extrapolated and target points
    dist_matrix = np.linalg.norm(
        extrapolated_coords[:, None, :] - target_coords[None, :, :],
        axis=2
    )
    
    min_distance = np.min(dist_matrix)
    overlap_detected = min_distance <= overlap_threshold
    
    return overlap_detected, min_distance


def assess_connection_compatibility(
    tube1: TubeInfo,
    tube2: TubeInfo,
    end1: str,
    end2: str,
    overlap_threshold: float,
    min_seed: int,
    dist_extrapolate: float,
    poly_order: int
) -> Tuple[bool, float, bool, bool, float]:
    """
    Assess if two tube segments can be connected via trajectory extrapolation.
    
    Args:
        tube1: First tube information.
        tube2: Second tube information.
        end1: Connection point on tube1 ('start' or 'end').
        end2: Connection point on tube2 ('start' or 'end').
        overlap_threshold: Distance threshold for overlap in Angstroms.
        min_seed: Number of points for polynomial fitting.
        dist_extrapolate: Extrapolation distance in Angstroms.
        poly_order: Polynomial order for fitting.
    
    Returns:
        Tuple containing:
        - can_connect: Whether connection is possible
        - min_distance: Minimum distance between trajectories
        - reverse1: Whether tube1 needs reversal
        - reverse2: Whether tube2 needs reversal
        - end_to_end_distance: Simple endpoint distance
    """
    coords1 = tube1.coords
    coords2 = tube2.coords
    
    # Calculate direct endpoint distance
    endpoint1 = coords1[-1] if end1 == 'end' else coords1[0]
    endpoint2 = coords2[0] if end2 == 'start' else coords2[-1]
    end_to_end_distance = np.linalg.norm(endpoint1 - endpoint2)
    
    # Prepare tube1 for extrapolation (reverse if connecting from start)
    if end1 == 'end':
        fit_coords = coords1
        reverse1 = False
    else:
        fit_coords = np.flipud(coords1)
        reverse1 = True
    
    # Extrapolate tube1's trajectory
    extrapolated = extrapolate_trajectory(
        fit_coords, min_seed, dist_extrapolate, poly_order
    )
    
    if extrapolated is None:
        return False, float('inf'), False, False, end_to_end_distance
    
    # Prepare target region on tube2
    target_buffer_size = min_seed * 2
    
    if end2 == 'start':
        target_coords = coords2[:target_buffer_size]
        reverse2 = False
    else:
        target_coords = np.flipud(coords2[-target_buffer_size:])
        reverse2 = True
    
    # Check for trajectory overlap
    overlap_detected, min_distance = detect_trajectory_overlap(
        extrapolated, target_coords, overlap_threshold
    )
    
    if not overlap_detected:
        return False, min_distance, False, False, end_to_end_distance
    
    return True, min_distance, reverse1, reverse2, end_to_end_distance


def assess_mutual_connection(
    tube1: TubeInfo,
    tube2: TubeInfo,
    end1: str,
    end2: str,
    overlap_threshold: float,
    min_seed: int,
    dist_extrapolate: float,
    poly_order: int
) -> Tuple[bool, float, bool, bool, float]:
    """
    Assess a connection by extrapolating from each tube toward the other.

    Both extrapolations must reach the other tube. Testing only tube1 -> tube2
    makes the result depend on tube order, and accepting a hit from either side
    merges more distinct filaments that happen to lie on one tube's path.
    A tube with fewer than min_seed points cannot be extrapolated, so the pair
    is then judged on the other tube alone.

    Arguments and return value are the same as assess_connection_compatibility.
    """
    results = []
    for source, target, source_end, target_end in (
        (tube1, tube2, end1, end2),
        (tube2, tube1, end2, end1),
    ):
        if source.n_points >= min_seed:
            results.append(assess_connection_compatibility(
                source, target, source_end, target_end,
                overlap_threshold, min_seed, dist_extrapolate, poly_order
            ))

    if not results or not all(r[0] for r in results):
        return False, float('inf'), False, False, float('inf')

    min_distance = min(r[1] for r in results)
    return True, min_distance, end1 == 'start', end2 == 'end', results[0][4]


def is_endpoint_to_endpoint_junction(
    coords1: np.ndarray,
    coords2: np.ndarray,
    overlap_threshold: float,
    end_fraction: float = 0.15
) -> Tuple[bool, float]:
    """
    Direction-agnostic fallback for tubes that are already touching but whose
    forward polynomial extrapolation misses each other (e.g. the filament kinks
    or bends right at the break, so a straight-line projection from one tip
    heads the wrong way). Finds the single closest approach point between the
    two full point clouds, and accepts it only if that point sits near a tip of
    BOTH tubes — not spread along their middle, which would instead mean they
    are just running close and parallel (e.g. adjacent doublet rows) and are
    genuinely separate filaments that should stay unconnected.

    Returns (is_junction, min_distance).
    """
    if len(coords1) < 2 or len(coords2) < 2:
        return False, float('inf')

    tree2 = cKDTree(coords2)
    dist1, idx2 = tree2.query(coords1)
    i1 = int(np.argmin(dist1))
    min_distance = float(dist1[i1])

    if min_distance > overlap_threshold:
        return False, min_distance

    i2 = int(idx2[i1])

    def near_tip(coords: np.ndarray, index: int) -> bool:
        centered = coords - coords.mean(axis=0)
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ Vt[0]
        lo, hi = proj.min(), proj.max()
        span = hi - lo
        if span <= 0:
            return True
        normalized = (proj[index] - lo) / span
        return normalized < end_fraction or normalized > 1 - end_fraction

    if near_tip(coords1, i1) and near_tip(coords2, i2):
        return True, min_distance

    return False, min_distance


def find_tube_connections(
    df: pd.DataFrame,
    angpix: float,
    overlap_threshold: float,
    min_seed: int,
    dist_extrapolate: float,
    poly_order: int
) -> List[Dict[str, Any]]:
    """
    Identify all possible connections between tube segments.
    
    Args:
        df: DataFrame containing particle data.
        angpix: Pixel size in Angstroms.
        overlap_threshold: Overlap detection threshold in Angstroms.
        min_seed: Number of points for polynomial fitting.
        dist_extrapolate: Extrapolation distance in Angstroms.
        poly_order: Polynomial order for fitting for seed.
    
    Returns:
        List of connection dictionaries with metadata.
    """
    tube_ids = df['rlnHelicalTubeID'].unique()
    
    # Extract information for all tubes
    tubes = {}
    for tube_id in tube_ids:
        tube_info = extract_tube_info(df, tube_id, angpix)
        if tube_info is not None:
            tubes[tube_id] = tube_info
    
    # Test all possible connection configurations
    connection_types = [
        ('end', 'start', 'Line1_end → Line2_start'),
        ('end', 'end', 'Line1_end → Line2_end (reverse Line2)'),
        ('start', 'start', 'Line1_start → Line2_start (reverse Line1)'),
        ('start', 'end', 'Line1_start → Line2_end (reverse both)'),
    ]
    
    connections = []
    tube_ids_list = list(tubes.keys())
    
    for i, tube_id1 in enumerate(tube_ids_list):
        for tube_id2 in tube_ids_list[i + 1:]:
            best_connection = None
            best_score = float('inf')
            
            # Try all connection configurations
            for end1, end2, description in connection_types:
                can_connect, min_dist, rev1, rev2, simple_dist = assess_mutual_connection(
                    tubes[tube_id1],
                    tubes[tube_id2],
                    end1, end2,
                    overlap_threshold,
                    min_seed,
                    dist_extrapolate,
                    poly_order
                )
                if can_connect and min_dist < best_score:
                    best_score = min_dist
                    best_connection = {
                        'tube_id1': tube_id1,
                        'tube_id2': tube_id2,
                        'min_overlap_dist': min_dist,
                        'simple_end_distance': simple_dist,
                        'reverse1': rev1,
                        'reverse2': rev2,
                        'connection_type': description,
                        'n_points1': tubes[tube_id1].n_points,
                        'n_points2': tubes[tube_id2].n_points
                    }

            # Fallback: forward extrapolation from either tip can miss a pair that's
            # already touching if the filament kinks right at the break.
            is_junction, raw_dist = is_endpoint_to_endpoint_junction(
                tubes[tube_id1].coords, tubes[tube_id2].coords, overlap_threshold
            )
            if is_junction and raw_dist < best_score:
                best_score = raw_dist
                best_connection = {
                    'tube_id1': tube_id1,
                    'tube_id2': tube_id2,
                    'min_overlap_dist': raw_dist,
                    'simple_end_distance': raw_dist,
                    'reverse1': False,
                    'reverse2': False,
                    'connection_type': 'Endpoint proximity (bypasses extrapolation)',
                    'n_points1': tubes[tube_id1].n_points,
                    'n_points2': tubes[tube_id2].n_points
                }

            if best_connection is not None:
                connections.append(best_connection)
    
    return connections


class UnionFind:
    """Union-Find data structure for grouping connected tubes."""
    
    def __init__(self):
        self.parent = {}
    
    def find(self, x: int) -> int:
        """Find root of element with path compression."""
        if x not in self.parent:
            self.parent[x] = x
        
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        
        return self.parent[x]
    
    def union(self, x: int, y: int) -> None:
        """Unite two sets."""
        root_x = self.find(x)
        root_y = self.find(y)
        
        if root_x != root_y:
            self.parent[root_y] = root_x
    
    def get_groups(self, elements: List[int]) -> Dict[int, List[int]]:
        """Group elements by their root."""
        groups = {}
        for element in elements:
            root = self.find(element)
            if root not in groups:
                groups[root] = []
            groups[root].append(element)
        return groups


def merge_connected_tubes(
    df: pd.DataFrame,
    connections: List[Dict[str, Any]]
) -> Tuple[pd.DataFrame, Dict[int, int]]:
    """
    Merge tubes identified as connected using Union-Find algorithm.
    
    Args:
        df: DataFrame containing particle data.
        connections: List of connection dictionaries from find_tube_connections.
    
    Returns:
        Tuple containing:
        - Merged DataFrame with updated tube IDs
        - Mapping from old tube IDs to new tube IDs
    """
    uf = UnionFind()
    
    # Build connected components
    for conn in connections:
        uf.union(conn['tube_id1'], conn['tube_id2'])
    
    # Group tubes by connected components
    tube_ids = df['rlnHelicalTubeID'].unique()
    groups = uf.get_groups(tube_ids.tolist())
    
    # Create mapping to new consecutive tube IDs
    tube_id_mapping = {}
    for new_id, (_, tube_list) in enumerate(groups.items(), start=1):
        for tube_id in tube_list:
            tube_id_mapping[tube_id] = new_id
    
    # Apply mapping to DataFrame
    df_merged = df.copy()
    df_merged['rlnHelicalTubeID'] = df_merged['rlnHelicalTubeID'].map(tube_id_mapping)
    
    return df_merged, tube_id_mapping


def fit_and_resample_tube(
    tube_data: pd.DataFrame,
    poly_order: int,
    sample_step: float,
    angpix: float,
    tube_id: int
) -> List[Dict[str, Any]]:
    """
    Fit polynomial curve to tube and resample at regular intervals.
    
    Args:
        tube_data: DataFrame with tube particle data (coordinates in pixels).
        poly_order: Polynomial order for curve fitting.
        sample_step: Resampling step size in Angstroms.
        angpix: Pixel size in Angstroms.
        tube_id: Tube ID for output particles.
    
    Returns:
        List of resampled particle dictionaries (coordinates in pixels).
    """
    from .fit import resample
    
    # Convert coordinates from pixels to Angstroms
    coords = tube_data[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].values * angpix
    n_points = len(coords)
    
    # Validate sufficient points for fitting
    if n_points < poly_order + 1:
        print(f"  Warning: Tube {tube_id} has {n_points} points, "
              f"insufficient for polynomial order {poly_order}. Skipping.")
        return []
    
    # Extract metadata
    tomo_name = (
        tube_data['rlnTomoName'].iloc[0]
        if 'rlnTomoName' in tube_data.columns and not tube_data['rlnTomoName'].empty
        else "Unknown"
    )
    
    # Determine primary axis (dimension with largest range)
    ranges = np.ptp(coords, axis=0)
    
    if ranges[0] >= ranges[1]:  # X is primary axis
        independent_var = coords[:, 0]
        dependent_y = coords[:, 1]
        dependent_z = coords[:, 2]
        mode = 1
    else:  # Y is primary axis
        independent_var = coords[:, 1]
        dependent_y = coords[:, 0]
        dependent_z = coords[:, 2]
        mode = 2
    
    # Fit polynomials
    poly_y = np.poly1d(np.polyfit(independent_var, dependent_y, poly_order))
    poly_z = np.poly1d(np.polyfit(independent_var, dependent_z, poly_order))
    
    # Resample along fitted curve
    integration_step = sample_step / INTEGRATION_STEP_DIVISOR
    start = independent_var.min()
    end = independent_var.max()
    
    resampled_points = resample(
        poly_y, poly_z, start, end, mode,
        tube_id - 1,  # cluster_id is 0-indexed in original code
        tomo_name, sample_step, angpix,
        integration_step
    )
    
    # Convert coordinates back from Angstroms to pixels
    for point in resampled_points:
        point['rlnCoordinateX'] /= angpix
        point['rlnCoordinateY'] /= angpix
        point['rlnCoordinateZ'] /= angpix
    
    return resampled_points


def refit_and_resample_all_tubes(
    df: pd.DataFrame,
    poly_order: int,
    sample_step: float,
    angpix: float
) -> pd.DataFrame:
    """
    Renumber tube IDs consecutively and refit/resample all tubes.
    
    Args:
        df: DataFrame with merged tubes.
        poly_order: Polynomial order for curve fitting.
        sample_step: Resampling step size in Angstroms.
        angpix: Pixel size in Angstroms.
    
    Returns:
        DataFrame with resampled particles (coordinates in pixels).
    """
    print(f"\n{'='*60}")
    print("Post-Merging Refit & Resample")
    print(f"{'='*60}")
    print(f"  Polynomial Order: {poly_order}")
    print(f"  Resampling Step:  {sample_step:.2f} Å")
    
    # Renumber tube IDs consecutively
    unique_ids = df['rlnHelicalTubeID'].unique()
    id_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_ids, start=1)}
    
    df_renumbered = df.copy()
    df_renumbered['rlnHelicalTubeID'] = df_renumbered['rlnHelicalTubeID'].map(id_mapping)
    
    # Resample each tube
    all_resampled = []
    
    for new_id in sorted(id_mapping.values()):
        tube_data = df_renumbered[df_renumbered['rlnHelicalTubeID'] == new_id]
        resampled = fit_and_resample_tube(tube_data, poly_order, sample_step, angpix, new_id)
        all_resampled.extend(resampled)
    
    if not all_resampled:
        print("  Warning: Resampling failed. Returning renumbered data without resampling.")
        return df_renumbered
    
    # Create output DataFrame
    df_output = pd.DataFrame(all_resampled)
        
    print(f"  ✓ Resampled {df_output['rlnHelicalTubeID'].nunique()} tubes "
          f"into {len(df_output)} particles")
    
    # Ensure standard column order
    required_cols = [
        'rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ',
        'rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi',
        'rlnHelicalTubeID', 'rlnTomoName', 'rlnImagePixelSize'
    ]
    
    
    # Fill missing columns with defaults
    for col in required_cols:
        if col not in df_output.columns:
            df_output[col] = 0.0
    
    return df_output[required_cols]
    
    
def _euler_to_frames(angles: np.ndarray) -> Rotation:
    """RELION Rot/Tilt/Psi (N x 3, degrees) -> particle-to-tomogram rotations."""
    return Rotation.from_euler('ZYZ', -angles[:, ::-1], degrees=True)


def _frames_to_euler(frames: Rotation) -> np.ndarray:
    """Inverse of _euler_to_frames, with Tilt in [0, 180] and Rot/Psi in [-180, 180)."""
    minus_psi, tilt, minus_rot = frames.as_euler('ZYZ', degrees=True).T
    # as_euler gives a positive middle angle, where this convention needs -Tilt;
    # (a, b, c) and (a+180, -b, c+180) are the same rotation
    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0
    return np.column_stack([wrap(-minus_rot - 180.0), tilt, wrap(-minus_psi - 180.0)])


def _rot_ramp_per_angstrom(position: np.ndarray, rot: np.ndarray) -> float:
    """
    Slope of a deliberate Rot ramp along a tube (as added by Twist), else 0.

    Predicted Rot also drifts a little, but continuing that drift past the end of
    a tube is less accurate than holding Rot constant, so it must not count.
    """
    if len(rot) < 5 or np.ptp(position) <= 0:
        return 0.0
    unwrapped = np.degrees(np.unwrap(np.radians(rot)))
    slope, offset = np.polyfit(position, unwrapped, 1)
    change = abs(slope) * np.ptp(position)
    residual = np.std(unwrapped - (slope * position + offset))
    is_exact = change > 1.0 and residual < 0.01 * change   # Twist on top of Rot = 0
    is_large = change > 45.0 and residual < 0.1 * change   # Twist on top of predicted Rot
    return float(slope) if is_exact or is_large else 0.0


def angles_from_reference_tube(
    coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_angles: np.ndarray,
) -> np.ndarray:
    """
    Orient the points of a joined tube using one of the tubes it was made from.

    Along the reference tube, its own orientations are interpolated. Beyond its
    ends, the orientation at that end is carried along the curve, turning only as
    much as the curve bends; a Twist ramp is continued.

    Args:
        coords: Joined tube points in order along the curve (N x 3).
        ref_coords: Reference tube points (M x 3), same units.
        ref_angles: Reference Rot/Tilt/Psi in degrees (M x 3).

    Returns:
        Rot/Tilt/Psi for each joined point (N x 3).
    """
    steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    position = np.concatenate([[0.0], np.cumsum(steps)])
    tangents = np.gradient(coords, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

    # Where each reference point sits along the joined curve
    _, nearest = cKDTree(coords).query(ref_coords)
    ref_position = position[nearest] + np.sum(
        (ref_coords - coords[nearest]) * tangents[nearest], axis=1)
    ref_position, unique = np.unique(ref_position, return_index=True)
    ref_angles = ref_angles[unique]
    ref_frames = _euler_to_frames(ref_angles)

    inside = np.clip(position, ref_position[0], ref_position[-1])
    frames = Slerp(ref_position, ref_frames)(inside) if len(unique) > 1 else ref_frames[
        np.zeros(len(coords), dtype=int)]

    # Beyond the reference tube: follow the bend of the curve ...
    end_tangents = np.column_stack([np.interp(inside, position, tangents[:, i]) for i in range(3)])
    end_tangents /= np.linalg.norm(end_tangents, axis=1, keepdims=True)
    axis = np.cross(end_tangents, tangents)
    sin = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sin, np.sum(end_tangents * tangents, axis=1))
    outside = position != inside
    bend = np.where((outside & (sin > 1e-9))[:, None],
                    axis / np.maximum(sin, 1e-9)[:, None] * angle[:, None], 0.0)
    # ... and continue the Twist ramp, if there is one
    roll = _rot_ramp_per_angstrom(ref_position, ref_angles[:, 0]) * (position - inside)
    frames = Rotation.from_rotvec(bend) * frames * Rotation.from_euler('Z', -roll[:, None], degrees=True)

    return _frames_to_euler(frames)


def join_two_tubes(
    df: pd.DataFrame,
    tube_id_a: int,
    tube_id_b: int,
    poly_order: int,
    sample_step: float,
    angpix: float
) -> pd.DataFrame:
    """
    Manually merge two tube IDs into one filament.

    Only the merged tube is refit/resampled into one smooth curve through both
    original segments. Its angles come from the longer of the two tubes (see
    angles_from_reference_tube), so the whole merged tube gets one consistent
    Rot and polarity. If that tube has no real orientation yet (rlnAngleRot all 0,
    i.e. Predict or Twist hasn't been run), the angles follow the new curve shape
    with rlnAngleRot = 0, as after Fit. Every OTHER tube's particles are left completely untouched --
    identical coordinates and angles -- so a downstream Predict re-run only
    needs to actually change the merged tube; re-running Predict on the whole
    file afterward is still safe, since untouched tubes' positions didn't
    move and should map back to the same angles.

    Args:
        df: DataFrame with particle data (coordinates in pixels).
        tube_id_a: Tube ID to keep.
        tube_id_b: Tube ID to merge into tube_id_a.
        poly_order: Polynomial order for the merged tube's refit.
        sample_step: Resampling step size in Angstroms.
        angpix: Pixel size in Angstroms.

    Returns:
        DataFrame with the two tubes merged and refit; all other tubes
        unchanged apart from consecutive ID renumbering (a relabeling only).
    """
    required_cols = [
        'rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ',
        'rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi',
        'rlnHelicalTubeID', 'rlnTomoName', 'rlnImagePixelSize'
    ]

    existing_ids = set(df['rlnHelicalTubeID'].unique())
    if tube_id_a not in existing_ids or tube_id_b not in existing_ids:
        raise ValueError(f"Tube IDs {tube_id_a} and/or {tube_id_b} not found in data")
    if tube_id_a == tube_id_b:
        raise ValueError("Cannot join a tube with itself")

    df_merged = df.copy()
    df_merged.loc[df_merged['rlnHelicalTubeID'] == tube_id_b, 'rlnHelicalTubeID'] = tube_id_a

    # The longer tube is the angle reference; tube_id_a if they are equal
    tube_a = df[df['rlnHelicalTubeID'] == tube_id_a]
    tube_b = df[df['rlnHelicalTubeID'] == tube_id_b]
    reference_id, reference = (
        (tube_id_b, tube_b) if len(tube_b) > len(tube_a) else (tube_id_a, tube_a))

    other_tubes = df_merged[df_merged['rlnHelicalTubeID'] != tube_id_a].copy()
    joined_tube = df_merged[df_merged['rlnHelicalTubeID'] == tube_id_a]

    resampled = fit_and_resample_tube(joined_tube, poly_order, sample_step, angpix, tube_id_a)
    if not resampled:
        raise ValueError(
            "Refit failed for the joined tube (insufficient points for the chosen polynomial order)")
    joined_df = pd.DataFrame(resampled)

    coord_cols = ['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']
    angle_cols = ['rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi']
    if (len(joined_df) > 1 and all(c in reference.columns for c in angle_cols)
            and (reference['rlnAngleRot'] != 0).any()):
        joined_df[angle_cols] = angles_from_reference_tube(
            joined_df[coord_cols].to_numpy(dtype=float) * angpix,
            reference[coord_cols].to_numpy(dtype=float) * angpix,
            reference[angle_cols].to_numpy(dtype=float),
        )
        print(f"  Angles of the joined tube taken from tube {reference_id} "
              f"({len(reference)} particles, the longer one)")
    else:
        print(f"  Tube {reference_id} has no rlnAngleRot yet: joined tube keeps rlnAngleRot = 0. "
              "Run Predict or Twist after joining.")

    for col in required_cols:
        if col not in other_tubes.columns:
            other_tubes[col] = 0.0
        if col not in joined_df.columns:
            joined_df[col] = 0.0

    combined = pd.concat(
        [other_tubes[required_cols], joined_df[required_cols]], ignore_index=True
    )

    # Renumber consecutively -- a relabeling only, doesn't touch any row's data
    unique_ids = combined['rlnHelicalTubeID'].unique()
    id_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_ids, start=1)}
    combined['rlnHelicalTubeID'] = combined['rlnHelicalTubeID'].map(id_mapping)

    return combined


def resolve_overlapping_tubes(
    df: pd.DataFrame,
    angpix: float,
    overlap_dist: float,
    poly_order_final: int,
    sample_step: float,
    min_overlap_points: int = 3,
    contained_fraction: float = 0.7,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Detect and merge heavily overlapping tube fragments.

    Idea:
      * If two tubes have many points closer than `overlap_dist` Ã,
        and one tube is largely contained inside the other
        (fraction of overlapping points >= contained_fraction),
        treat them as one filament and merge them.
      * Merging is done via existing merge + refit + resample pipeline,
        so the final trajectory is smooth.

    Args:
        df: DataFrame after normal connect_tubes() iterations.
        angpix: Pixel size in Angstroms.
        overlap_dist: Distance threshold in Ã to consider points overlapping.
        poly_order_final: Poly order for final refit.
        sample_step: Resampling step size in Ã.
        min_overlap_points: Minimum number of overlapping points
                            before we consider a pair.
        contained_fraction: Minimum fraction of a tube's points that must be
                            overlapping to be treated as a duplicate fragment.
        debug: If True, print detailed info for each overlapping pair.

    Returns:
        DataFrame with overlapping tube fragments merged and resampled.
    """
    if df.empty:
        return df

    tube_ids = sorted(df['rlnHelicalTubeID'].unique())
    connections: List[Dict[str, Any]] = []

    print("\n" + "=" * 60)
    print("Resolving heavily overlapping tube fragments")
    print("=" * 60)

    for i, tube1 in enumerate(tube_ids):
        df1 = df[df['rlnHelicalTubeID'] == tube1]
        if len(df1) < 2:
            continue

        coords1 = df1[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].values * angpix

        for tube2 in tube_ids[i + 1:]:
            df2 = df[df['rlnHelicalTubeID'] == tube2]
            if len(df2) < 2:
                continue

            coords2 = df2[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].values * angpix

            # Pairwise distances between all points in tube1 and tube2
            diff = coords1[:, None, :] - coords2[None, :, :]
            dists = np.linalg.norm(diff, axis=2)

            min1 = dists.min(axis=1)  # nearest point on tube2 for each tube1 point
            min2 = dists.min(axis=0)  # nearest point on tube1 for each tube2 point

            overlap_mask1 = min1 < overlap_dist
            overlap_mask2 = min2 < overlap_dist

            count1 = int(overlap_mask1.sum())
            count2 = int(overlap_mask2.sum())

            if max(count1, count2) < min_overlap_points:
                # Not enough overlapping points to care
                continue

            frac1 = count1 / len(coords1)
            frac2 = count2 / len(coords2)

            # Only consider pairs where one tube is largely contained inside the other
            if max(frac1, frac2) < contained_fraction:
                # Likely just a short crossing; leave as separate tubes
                continue

            min_overlap = float(dists.min())
            connections.append(
                {
                    "tube_id1": int(tube1),
                    "tube_id2": int(tube2),
                    "min_overlap_dist": min_overlap,
                }
            )

            if debug:
                print(
                    f"  Candidate overlap: {tube1} â {tube2}  "
                    f"min_dist={min_overlap:.1f} Ã  "
                    f"frac1={frac1:.2f}, frac2={frac2:.2f}"
                )

    if not connections:
        print("  No heavy overlaps detected")
        return df

    print(f"  Found {len(connections)} overlapping tube pairs to merge")

    # Merge and refit using the existing pipeline utilities
    df_merged, _ = merge_connected_tubes(df, connections)

    print(f"  Merged {df['rlnHelicalTubeID'].nunique() - df_merged['rlnHelicalTubeID'].nunique()} tube groups")
    print("  Refitting & resampling merged overlaps...")

    df_final = refit_and_resample_all_tubes(
        df_merged,
        poly_order_final,
        sample_step,
        angpix,
    )

    return df_final


def connect_tubes_once(
    df: pd.DataFrame,
    angpix: float,
    overlap_threshold: float,
    min_seed: int,
    dist_extrapolate: float,
    poly_order_seed: int,
    poly_order_final: int,
    sample_step: float,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Single pass of tube connection pipeline.
    
    Executes one round of the tube connection pipeline:
    1. Find and merge connections at the given extrapolation distance
    2. Refit and resample merged tubes with polynomial curves
    
    Args:
        df: DataFrame with particle data (coordinates in pixels).
        angpix: Pixel size in Angstroms.
        overlap_threshold: Maximum distance in Angstroms to consider tubes connected.
        min_seed: Number of points to use for trajectory fitting.
        dist_extrapolate: Distance to extrapolate trajectories in Angstroms.
        poly_order_seed: Polynomial order for extrapolation fitting.
        poly_order_final: Polynomial order for final curve fitting.
        sample_step: Resampling step size in Angstroms.
        debug: If True, print detailed distance information for all connections.
    
    Returns:
        DataFrame with connected and resampled tubes (coordinates in pixels).
    """
    tubes_before = df['rlnHelicalTubeID'].nunique()
    
    # Find connections
    connections = find_tube_connections(
        df,
        angpix,
        overlap_threshold,
        min_seed,
        dist_extrapolate,
        poly_order_seed
    )

    # Debug mode: show top 5 closest tube pairs (regardless of connection threshold)
    if debug:
        print(f"\n    {'='*56}")
        print(f"    DEBUG: Top 5 closest tube pairs")
        print(f"    {'='*56}")
        
        # Get all unique tube IDs
        tube_ids = sorted(df['rlnHelicalTubeID'].unique())
        
        # Calculate pairwise distances between all tube endpoints
        min_distances = []
        for i, tube1 in enumerate(tube_ids):
            for tube2 in tube_ids[i+1:]:
                # Get endpoints for both tubes
                df1 = df[df['rlnHelicalTubeID'] == tube1].copy()
                df2 = df[df['rlnHelicalTubeID'] == tube2].copy()
                
                if len(df1) < 2 or len(df2) < 2:
                    continue
                
                # Calculate minimum distance between any endpoints
                coords1 = df1[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].values
                coords2 = df2[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].values
                
                # Get first and last points
                ends1 = np.array([coords1[0], coords1[-1]])
                ends2 = np.array([coords2[0], coords2[-1]])
                
                # Calculate all endpoint-to-endpoint distances
                min_dist = float('inf')
                for end1 in ends1:
                    for end2 in ends2:
                        dist = np.linalg.norm((end1 - end2) * angpix)
                        min_dist = min(min_dist, dist)
                
                min_distances.append({
                    'tube1': tube1,
                    'tube2': tube2,
                    'distance': min_dist
                })
        
        # Sort by distance and show top 5
        min_distances.sort(key=lambda x: x['distance'])
        for i, pair in enumerate(min_distances[:5], 1):
            threshold_marker = "✓" if pair['distance'] <= overlap_threshold else "✗"
            print(f"    {i}. Tubes {pair['tube1']:4d} ↔ {pair['tube2']:4d}: "
                  f"{pair['distance']:6.1f} Å {threshold_marker}")
        
        print(f"    {'='*56}")
        print(f"    (✓ = within threshold, ✗ = exceeds threshold)\n")
    
    if not connections:
        print(f"    No connections found")
        return df
    
    print(f"    Found {len(connections)} potential connections")
    
    # Debug mode: print all connection distances
    if debug:
        print(f"\n    {'='*56}")
        print(f"    DEBUG: All connection distances")
        print(f"    {'='*56}")
        for i, conn in enumerate(connections, 1):
            print(f"    {i:3d}. Tubes {conn['tube_id1']:4d} ↔ {conn['tube_id2']:4d}: "
                  f"{conn['min_overlap_dist']:6.1f} Å")
        print(f"    {'='*56}\n")
    else:
        # Show top 3 connections only
        for i, conn in enumerate(connections[:3], 1):
            print(f"      {i}. Tubes {conn['tube_id1']} ↔ {conn['tube_id2']}: "
                  f"{conn['min_overlap_dist']:.1f} Å")
        if len(connections) > 3:
            print(f"      ... and {len(connections) - 3} more")
    
    # Merge connected tubes
    df_merged, _ = merge_connected_tubes(df, connections)
    
    tubes_after = df_merged['rlnHelicalTubeID'].nunique()
    merges = tubes_before - tubes_after
    
    print(f"    Merged {merges} tube groups")
    print(f"    Remaining tubes: {tubes_after}")
    
    # Refit and resample
    print(f"    Refitting and resampling...")
    df_final = refit_and_resample_all_tubes(
        df_merged,
        poly_order_final,
        sample_step,
        angpix
    )
    
    return df_final


def connect_tubes(
    df: pd.DataFrame,
    angpix: float,
    overlap_threshold: float,
    min_seed: int,
    dist_extrapolate: float,
    poly_order_seed: int,
    poly_order_final: int,
    sample_step: float,
    max_iterations: int = 2,
    dist_scale: float = 1.0,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Complete tube connection pipeline with multiple rounds.
    
    Executes the full pipeline for connecting broken helical tubes:
    1. Runs multiple rounds of connection attempts
    2. Each round: find connections → merge → refit → resample
    3. The refitting between rounds can reveal new connection opportunities
    
    Args:
        df: DataFrame with particle data (coordinates in pixels).
        angpix: Pixel size in Angstroms.
        overlap_threshold: Maximum distance in Angstroms to consider tubes connected.
        min_seed: Number of points to use for trajectory fitting.
        dist_extrapolate: Distance to extrapolate trajectories in Angstroms.
        poly_order_seed: Polynomial order for extrapolation fitting.
        poly_order_final: Polynomial order for final curve fitting.
        sample_step: Resampling step size in Angstroms.
        max_iterations: Maximum number of connection iterations (default: 2).
        dist_scale: Scaling factor for extrapolation distance per iteration (default: 1.0).
        debug: If True, print detailed distance information for all connections.
    
    Returns:
        DataFrame with connected and resampled tubes (coordinates in pixels).
    """
    print("\n" + "="*60)
    print("TUBE CONNECTION PIPELINE")
    print("="*60)
        
    tubes_initial = df['rlnHelicalTubeID'].nunique()
    particles_initial = len(df)
    

    print(f"\nInitial data: {tubes_initial} tubes, {particles_initial} particles")
    print(f"\nConnection parameters:")
    print(f"  Pixel Size:     {angpix:.1f} Å/pixel")
    print(f"  Overlap threshold:     {overlap_threshold:.1f} Å")
    print(f"  Extrapolation distance: {dist_extrapolate:.1f} Å")
    print(f"  Distance scaling:      {dist_scale}x per iteration")
    print(f"  Max iterations:        {max_iterations}")
    print(f"  Seed points:           {min_seed}")
    print(f"  Seed poly order:       {poly_order_seed}")
    print(f"  Final poly order:      {poly_order_final}")
    print(f"  Resampling step:       {sample_step:.1f} Å")
    if debug:
        print(f"  Debug mode:            ON")
    
    # Multiple iterations of connection
    df_current = df.copy()
    total_merges = 0
    current_dist = dist_extrapolate
    
    for iteration in range(1, max_iterations + 1):
        print(f"\n{'='*60}")
        print(f"ITERATION {iteration}/{max_iterations} (extrapolation: {current_dist:.1f} Å)")
        print(f"{'='*60}")
        
        tubes_before = df_current['rlnHelicalTubeID'].nunique()
        
        # Run one connection pass
        df_current = connect_tubes_once(
            df_current,
            angpix,
            overlap_threshold,
            min_seed,
            current_dist,
            poly_order_seed,
            poly_order_final,
            sample_step,
            debug=debug
        )
        

        tubes_after = df_current['rlnHelicalTubeID'].nunique()
        merges_this_iter = tubes_before - tubes_after
        total_merges += merges_this_iter
        
        # Check if we should continue
        if merges_this_iter == 0:
            if iteration == 1:
                print(f"\n✓ No connections needed - tubes are well separated")
            else:
                print(f"\n✓ Converged (no new merges in iteration {iteration})")
            break
        
        # Scale distance for next iteration
        if iteration < max_iterations:
            current_dist *= dist_scale
            
    # Final pass: merge heavily overlapping duplicate fragments
    df_current = resolve_overlapping_tubes(
        df_current,
        angpix=angpix,
        overlap_dist=overlap_threshold,
        poly_order_final=poly_order_final,
        sample_step=sample_step,
        min_overlap_points=3,         # you can tune this
        contained_fraction=0.7,       # you can tune this
        debug=True,
    )

    # Final summary
    tubes_final = df_current['rlnHelicalTubeID'].nunique()
    particles_final = len(df_current)
    tubes_merged = tubes_initial - tubes_final
    
    
    print("\n" + "="*60)
    print("CONNECTION PIPELINE COMPLETE")
    print("="*60)
    print(f"  Total iterations: {min(iteration, max_iterations)}")
    print(f"  Tubes merged:     {tubes_merged}")
    print(f"  Final tubes:      {tubes_final}")
    print(f"  Final particles:  {particles_final} "
          f"({particles_final - particles_initial:+d})")
    print("="*60 + "\n")
    
    return df_current