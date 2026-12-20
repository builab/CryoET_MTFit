#!/usr/bin/env python3
"""
Predict particle angles for fitted tubes.

Each angle comes from the source that knows it best:
- Tilt and Psi from the line through the tube's particles
- the direction of that line from a vote of the original template-matching picks
- Rot from the picks, fitted smoothly along the tube

@Builab 2025
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from typing import Optional, Dict, Tuple

from .connect import _euler_to_frames, _frames_to_euler
from .io import validate_dataframe

# Column name constants
COORD_COLUMNS = ["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]
ANGLE_COLUMNS = ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]

# Default parameters
# Share of each tube's picks to use, best score first. Reversed picks are almost all in the
# lower-scoring half. It is a share per tube, not one score for all, because the missing
# wedge lowers every score of the tubes on the sides.
DEFAULT_LCC_KEEP_PERCENT = 50.0
DEFAULT_MAPPING_RADIUS = 100.0  # Angstroms
DEFAULT_MAX_DELTA = 20.0  # degrees
DEFAULT_ROT_WINDOW = 31  # particles
MAX_ROT_DRIFT = 0.012  # degrees per Angstrom, i.e. 1 degree per 82 A particle
MIN_AGREEMENT = np.cos(np.radians(45.0))  # picks further off the line are not used for Rot


def normalize_angle(angle: float) -> float:
    """Normalize angle to range [-180, 180]."""
    return ((angle + 180) % 360) - 180


def _tilt_psi_to_unit_vector(tilt: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """
    Reconstruct the direction a particle's long/symmetry axis points in the
    tomogram frame, from genuine RELION-convention Euler angles Tilt/Psi.

    Verified numerically against ArtiaX's own RELIONEulerRotation (the code
    that actually renders these angles in 3D): the matrix
    Rz(-psi)*Ry(-tilt)*Rz(-rot) applied to the reference Z-axis (0,0,1) gives
    forward = (-sin(tilt)cos(psi), sin(tilt)sin(psi), cos(tilt)) -- Rot drops
    out entirely (confirmed by direct numerical test: forward is identical
    across Rot=0/30/90/180 for fixed Tilt/Psi). That's consistent with Rot
    being the roll around the particle's own axis (why Twist targets it) and
    Tilt/Psi being what determines which way that axis actually points.

    This is the correct convention for angles from genuine 3D orientation
    search (e.g. the raw template-matching picks) -- NOT the same thing as
    fit.py's resample(), which fabricates its own Tilt/Psi from pure
    coordinate-tangent geometry and does not follow this convention (an
    earlier version of this function mixed the two up).
    """
    tilt_rad = np.radians(tilt)
    psi_rad = np.radians(psi)
    x = -np.sin(tilt_rad) * np.cos(psi_rad)
    y = np.sin(tilt_rad) * np.sin(psi_rad)
    z = np.cos(tilt_rad)
    return np.column_stack([x, y, z])


def _line_tangents(coords: np.ndarray) -> np.ndarray:
    """Unit direction of the line at each point of a tube, in row order."""
    tangents = np.gradient(coords, axis=0)
    norm = np.linalg.norm(tangents, axis=1, keepdims=True)
    return tangents / np.where(norm == 0, 1.0, norm)


def _unit_vector_to_tilt_psi(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of _tilt_psi_to_unit_vector, with Tilt in [0, 180]."""
    tilt = np.degrees(np.arccos(np.clip(vectors[:, 2], -1.0, 1.0)))
    psi = np.degrees(np.arctan2(vectors[:, 1], -vectors[:, 0]))
    return tilt, psi


def match_picks_to_tubes(
    df_input: pd.DataFrame,
    df_picks: pd.DataFrame,
    angpix: float,
    radius: float,
    lcc_keep_percent: float = DEFAULT_LCC_KEEP_PERCENT,
) -> Dict[int, pd.DataFrame]:
    """
    Assign each pick to the nearest tube and describe it relative to that tube's line.

    Picks further than `radius` (Angstroms) from every tube are ignored. If
    rlnLCCmax is available, only the best lcc_keep_percent of each tube is kept.

    Returns, per tube ID, a DataFrame with one row per pick:
        position  - distance along the line in Angstroms, from the tube's first particle
        agreement - cosine between the pick's axis and the line in row order
                    (+1 along it, -1 against it)
        weight    - rlnLCCmax, or 1
        rot_along, rot_against - the pick's Rot once its axis is turned onto the line,
                    for a tube pointing along or against row order
    """
    coords = df_input[COORD_COLUMNS].to_numpy(dtype=float) * angpix
    tube_ids = df_input['rlnHelicalTubeID'].to_numpy()
    tangents = np.zeros_like(coords)
    position = np.zeros(len(coords))
    for tube_id in pd.unique(tube_ids):
        rows = np.flatnonzero(tube_ids == tube_id)
        if len(rows) < 2:
            continue
        tangents[rows] = _line_tangents(coords[rows])
        steps = np.linalg.norm(np.diff(coords[rows], axis=0), axis=1)
        position[rows] = np.concatenate([[0.0], np.cumsum(steps)])

    pick_coords = df_picks[COORD_COLUMNS].to_numpy(dtype=float) * angpix
    angles = df_picks[ANGLE_COLUMNS].to_numpy(dtype=float)
    distance, nearest = cKDTree(coords).query(pick_coords)
    axes = _tilt_psi_to_unit_vector(angles[:, 1], angles[:, 2])
    lines = tangents[nearest]
    table = pd.DataFrame({
        'tube': tube_ids[nearest],
        'position': position[nearest] + np.sum((pick_coords - coords[nearest]) * lines, axis=1),
        'agreement': np.sum(axes * lines, axis=1),
        'weight': (df_picks['rlnLCCmax'].to_numpy(dtype=float)
                   if 'rlnLCCmax' in df_picks.columns else np.ones(len(df_picks))),
    })
    frames = _euler_to_frames(angles)
    for name, sign in (('rot_along', 1.0), ('rot_against', -1.0)):
        turned = _smallest_rotation(axes, sign * lines) * frames
        table[name] = _frames_to_euler(turned)[:, 0]

    table = table[distance <= radius]
    has_scores = 'rlnLCCmax' in df_picks.columns  # without scores there is no "best" to keep
    matched = {}
    for tube_id, picks in table.groupby('tube'):
        if has_scores and lcc_keep_percent < 100.0:
            keep = max(1, int(np.ceil(len(picks) * lcc_keep_percent / 100.0)))
            picks = picks.nlargest(keep, 'weight')
        matched[tube_id] = picks.sort_values('position')
    return matched


def _smallest_rotation(source: np.ndarray, target: np.ndarray) -> Rotation:
    """Smallest rotations turning unit vectors `source` onto `target` (both N x 3)."""
    axis = np.cross(source, target)
    sin = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sin, np.sum(source * target, axis=1))
    return Rotation.from_rotvec(axis / np.maximum(sin, 1e-12)[:, None] * angle[:, None])


def tube_directions(matched: Dict[int, pd.DataFrame]) -> Dict[int, Tuple[int, float]]:
    """
    Which way each tube points, by vote of its picks.

    A line has no direction of its own, and single picks are often reversed, so the
    side with more (score-weighted) picks wins.

    Returns, per tube ID, +1 (along row order) or -1 (against it) and the fraction of
    the vote for that direction.
    """
    directions = {}
    for tube_id, picks in matched.items():
        along = picks.loc[picks['agreement'] > 0, 'weight'].sum()
        total = picks['weight'].sum()
        share = along / total if total > 0 else 0.5
        directions[tube_id] = (1, share) if share >= 0.5 else (-1, 1.0 - share)
    return directions


def fit_rot_along_tube(
    position: np.ndarray,
    rot: np.ndarray,
    weight: np.ndarray,
    at: np.ndarray,
    window: float,
    max_delta: float = DEFAULT_MAX_DELTA,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth Rot along a tube from noisy picks.

    Rot drifts steadily along a tube, so picks are judged against the trend, never
    against the tube's average: near the ends the average is far from the true value.

    1. Find the straight trend that most picks agree on, whatever the outliers.
    2. Refine it to a gentle curve, ignoring picks more than max_delta from it.
    3. Follow the remaining picks locally, with a line fitted in a sliding window.

    Args:
        position: Position of each pick along the tube (Angstroms).
        rot: Rot of each pick (degrees).
        weight: Weight of each pick.
        at: Positions where Rot is wanted.
        window: Full width of the sliding window (Angstroms).
        max_delta: Largest deviation from the trend for a pick to be used (degrees).

    Returns:
        Rot at the wanted positions, and a mask of the picks that were used.
    """
    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0

    # 1. Straight trend: the slope for which the picks line up best
    center = np.average(position, weights=weight)
    x = position - center
    phasor = weight * np.exp(1j * np.radians(rot))
    slopes = np.linspace(-MAX_ROT_DRIFT, MAX_ROT_DRIFT, 481)
    if np.ptp(position) * MAX_ROT_DRIFT < max_delta:
        slopes = np.zeros(1)  # too short to tell a drift from noise
    sums = np.exp(-1j * np.radians(np.outer(slopes, x))) @ phasor
    best = np.argmax(np.abs(sums))
    trend = np.array([slopes[best], np.degrees(np.angle(sums[best]))])

    # 2. Gentle curve through the picks near the trend
    used = np.abs(wrap(rot - np.polyval(trend, x))) <= max_delta
    for _ in range(5):
        order = min(2, len(np.unique(np.round(x[used]))) - 1)
        if order < 1:
            break
        residual = wrap(rot - np.polyval(trend, x))
        unwrapped = np.polyval(trend, x) + residual
        scale = max(np.ptp(x[used]), 1.0)
        fit = np.polyfit(x[used] / scale, unwrapped[used], order, w=np.sqrt(weight[used]))
        trend = fit / scale ** np.arange(order, -1, -1)
        now_used = np.abs(wrap(rot - np.polyval(trend, x))) <= max_delta
        if not now_used.any() or np.array_equal(now_used, used):
            break
        used = now_used

    # 3. Local lines through what the curve leaves over. Where there are few picks,
    #    the small penalty pulls the result back to the curve.
    xu, wu = x[used], weight[used] / weight[used].mean()
    residual = wrap(rot[used] - np.polyval(trend, xu))
    result = np.empty(len(at))
    half = max(window / 2.0, 1.0)
    for i, p in enumerate(np.asarray(at) - center):
        u = (xu - p) / half
        k = np.where(np.abs(u) < 1, (1 - np.abs(u) ** 3) ** 3, 0.0) * wu
        s0, s1, s2 = k.sum() + 0.5, (k * u).sum(), (k * u * u).sum() + 0.5
        t0, t1 = (k * residual).sum(), (k * u * residual).sum()
        result[i] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
    return wrap(np.polyval(trend, np.asarray(at) - center) + result), used


def predict_angles(
    df_input: pd.DataFrame,
    df_template: Optional[pd.DataFrame] = None,
    angpix: float = 14.0,
    neighbor_radius: float = DEFAULT_MAPPING_RADIUS,
    lcc_keep_percent: float = DEFAULT_LCC_KEEP_PERCENT,
    max_delta: float = DEFAULT_MAX_DELTA,
    direction: int = 0,
    rot_smooth_window: int = DEFAULT_ROT_WINDOW,
) -> pd.DataFrame:
    """
    Predict the orientation of every particle of fitted tubes.

    Tilt and Psi come from the line through the tube's particles, which is much more
    accurate than single picks. The picks decide which way the line points (by vote)
    and give Rot, which is fitted smoothly along the tube.

    Args:
        df_input: Fitted tubes, particles in order along each tube.
        df_template: Original template-matching picks. Without it, the angles already
            in df_input are used as the picks.
        angpix: Pixel size in Angstroms.
        neighbor_radius: How far from the line picks are used (Angstroms).
        lcc_keep_percent: Percentage of each tube's picks to use, best rlnLCCmax first.
        max_delta: Picks further than this from the tube's Rot trend are ignored (degrees).
        direction: 1 reverses the angles in df_input first (only without df_template).
        rot_smooth_window: Width of the Rot smoothing window, in particles.

    Returns:
        df_input with new rlnAngleRot, rlnAngleTilt and rlnAnglePsi.
    """
    validate_dataframe(df_input, COORD_COLUMNS + ['rlnHelicalTubeID'])
    df_output = df_input.reset_index(drop=True)
    picks = df_template
    if picks is None:
        picks = df_output.copy()
        if direction == 1:
            picks['rlnAnglePsi'] = normalize_angle(picks['rlnAnglePsi'] + 180)
            picks['rlnAngleTilt'] = 180.0 - picks['rlnAngleTilt']
    validate_dataframe(picks, COORD_COLUMNS + ANGLE_COLUMNS)

    print(f"\n{'='*60}")
    print("ANGLES: TILT/PSI FROM THE LINE, DIRECTION AND ROT FROM THE PICKS")
    print(f"{'='*60}")

    matched = match_picks_to_tubes(df_output, picks, angpix, neighbor_radius, lcc_keep_percent)
    directions = tube_directions(matched)
    for column in ANGLE_COLUMNS:
        df_output[column] = df_output[column].astype(float) if column in df_output else 0.0

    for tube_id, tube in df_output.groupby('rlnHelicalTubeID'):
        if tube_id not in matched or len(tube) < 2:
            print(f"  ⚠ Tube {tube_id}: no picks within {neighbor_radius:.0f} Å of the line; "
                  "its angles are left as they were")
            continue
        tube_picks = matched[tube_id]
        sign, share = directions[tube_id]
        coords = tube[COORD_COLUMNS].to_numpy(dtype=float) * angpix
        tilt, psi = _unit_vector_to_tilt_psi(sign * _line_tangents(coords))

        # Rot of a reversed pick says nothing about the tube
        facing = tube_picks[tube_picks['agreement'] * sign > MIN_AGREEMENT]
        steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        position = np.concatenate([[0.0], np.cumsum(steps)])
        if facing.empty:
            print(f"  ⚠ Tube {tube_id}: no pick lies along the line; its Rot is left as it was")
            rot, n_used = tube['rlnAngleRot'].to_numpy(dtype=float), 0
        else:
            rot, used = fit_rot_along_tube(
                facing['position'].to_numpy(),
                facing['rot_along' if sign > 0 else 'rot_against'].to_numpy(),
                facing['weight'].to_numpy(), position,
                rot_smooth_window * np.median(steps), max_delta)
            n_used = int(used.sum())
        df_output.loc[tube.index, ANGLE_COLUMNS] = np.column_stack([rot, tilt, psi])

        print(f"  Tube {tube_id}: {len(tube)} particles, {len(tube_picks)} picks, "
              f"{share:.0%} agree on direction, {n_used} used for Rot")
        if share < 0.6:
            print(f"  ⚠ Tube {tube_id}: picks disagree on the direction, please check it")

    return df_output


def assign_twist_angles(
    df: pd.DataFrame,
    twist_angle: float,
    polarity_flips: Optional[Dict[int, int]] = None,
) -> pd.DataFrame:
    """
    Add a fixed angular increment per particle along each tube to the existing rlnAngleRot.

    rlnAnglePsi/rlnAngleTilt encode the filament's actual local tangent direction
    (see fit.py's resample(): Psi = tangent azimuth, Tilt = tangent elevation) --
    they describe where the tube physically points, not a roll around its own
    axis. rlnAngleRot, applied before Tilt/Psi in RELION's ZYZ convention, is the
    roll around the particle's own axis before it gets reoriented to point along
    the tangent -- that's the correct target for modeling real protofilament-to-
    protofilament twist. Incrementing Psi instead (an earlier version of this
    function did) rotates the apparent tube direction itself, and since the
    increment accumulates particle after particle, the misalignment from the
    true geometric path compounds down the tube, producing an increasingly
    curled/kinked result instead of a clean twist.

    Particles within each tube are ordered by projection onto the tube's principal axis
    (first PCA component). Particle i gets rlnAngleRot += i * twist_angle degrees, on top
    of whatever Rot was already assigned (e.g. by the predict step, from matched template
    particles' actual orientation). If rlnAngleRot is not present, it is initialized to 0
    before the twist increment is applied. Only rlnAngleRot is modified; other columns
    are left unchanged.

    PCA's principal axis has an inherent sign ambiguity (SVD can return either
    direction) with no connection to the tube's real biological polarity, so
    without correction two tubes with the same real-world orientation can get
    opposite ramp directions purely by numerical coincidence. To keep the
    ordering at least consistent tube-to-tube, the axis sign is anchored to
    match the tube's own existing row order (i.e. whatever consistent walk
    Fit/Connect/Predict's own resampling already established), rather than
    left to whatever SVD happens to return.

    That anchoring alone only guarantees self-consistency within each tube --
    not that the ramp is applied with the same real-world handedness across
    different tubes, since row order has no inherent connection to true
    plus/minus-end polarity either. If `polarity_flips` is given (see
    tube_directions(), from the original template-matching picks), each tube's increment is multiplied by its flip
    (+1 or -1) so the twist stays consistently handed relative to each
    tube's real polarity instead of just its arbitrary storage order.
    """
    if 'rlnHelicalTubeID' not in df.columns:
        raise ValueError("rlnHelicalTubeID column required for twist assignment")

    df_out = df.copy()
    if 'rlnAngleRot' not in df_out.columns:
        df_out['rlnAngleRot'] = 0.0
    # A STAR file with Rot = 0 everywhere is read as integers, which can't hold the ramp
    df_out['rlnAngleRot'] = df_out['rlnAngleRot'].astype(float)

    print(f"\n{'='*60}")
    print("TWIST ANGLE ASSIGNMENT")
    print(f"{'='*60}")
    print(f"  Twist angle per particle: {twist_angle}°")

    tube_ids = df_out['rlnHelicalTubeID'].unique()
    for tube_id in tube_ids:
        mask = df_out['rlnHelicalTubeID'] == tube_id
        group = df_out[mask]
        coords = group[COORD_COLUMNS].to_numpy(dtype=float)

        if len(coords) > 1:
            centered = coords - coords.mean(axis=0)
            _, _, Vt = np.linalg.svd(centered, full_matrices=False)
            projections = centered @ Vt[0]
            # Anchor the arbitrary SVD sign to the tube's own existing row
            # order, so ramp direction doesn't flip randomly between tubes.
            if projections[-1] < projections[0]:
                projections = -projections
            order = np.argsort(projections)
        else:
            order = np.array([0])

        flip = polarity_flips.get(tube_id, 1) if polarity_flips else 1
        indices = group.index[order]
        increment = np.arange(len(indices)) * twist_angle * flip
        df_out.loc[indices, 'rlnAngleRot'] = normalize_angle(
            df_out.loc[indices, 'rlnAngleRot'].to_numpy(dtype=float) + increment
        )

    print(f"  ✓ Assigned twist angles to {len(tube_ids)} tubes, "
          f"{len(df_out)} particles total")
    return df_out
