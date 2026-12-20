#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Group the tubes of a tomogram into cilia and number the doublets around each cilium.

Doublets are numbered clockwise, looking along the direction the particles point.
@Builab 2025
"""

import datetime
import json
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

from .io import validate_dataframe

COORD_COLUMNS = ['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']
REQUIRED_COLUMNS = COORD_COLUMNS + ['rlnAngleTilt', 'rlnAnglePsi', 'rlnHelicalTubeID']

MIN_TUBES = 5            # fewer tubes than this are strays, not a cilium
MAX_DOUBLETS = 9
IDS_PER_CILIUM = 10      # cilium 1 has tubes 1-9, cilium 2 has 11-19, ...
FIRST_STRAY_ID = 101
MIN_CILIA_DISTANCE = 1800.0  # Angstrom between the centres of two parallel cilia
SAME_DOUBLET = 350.0     # Angstrom; pieces of one doublet are < 300 apart, neighbors > 600
SAME_PLACE = 250.0       # Angstrom; a saved point still belongs to a tube this close

SORTED, NEEDS_MANUAL = 'sorted', 'needs_manual'


def _axes(tilt, psi):
    """Unit vectors along the particles' long axes."""
    tilt, psi = np.radians(np.asarray(tilt, float)), np.radians(np.asarray(psi, float))
    return np.column_stack([-np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), np.cos(tilt)])


def _directions_differ(tube_stats, labels, threshold):
    """True if every two groups of tubes point in directions more than `threshold` degrees apart."""
    axes = _axes(tube_stats['rlnAngleTilt'], tube_stats['rlnAnglePsi'])
    means = [axes[labels == label].mean(axis=0) for label in np.unique(labels)]
    means = [m / np.linalg.norm(m) for m in means]
    limit = np.cos(np.radians(threshold))
    return all(a @ b < limit for i, a in enumerate(means) for b in means[i + 1:])


def _positions_across(tube_stats):
    """Tube centres (Angstrom) with the component along the common direction removed."""
    axes = _axes(tube_stats['rlnAngleTilt'], tube_stats['rlnAnglePsi'])
    axes[axes @ axes[0] < 0] *= -1
    axis = axes.mean(axis=0)
    axis /= np.linalg.norm(axis)
    coords = tube_stats[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].to_numpy(float)
    return coords - np.outer(coords @ axis, axis)


def _split_by_position(coords, n):
    """Split tube positions into n compact groups. Returns a label per tube."""
    # Goes by the distance to the middle of each group. Linking nearest tubes instead would
    # mix up cilia that lie side by side, as their facing doublets are close together
    return KMeans(n_clusters=n, n_init=20, random_state=0).fit_predict(coords)


def compute_tube_medians(df):
    """Compute median values for each tube."""
    # Get pixel size (angpix) from the first row (should be same for all)
    angpix = df['rlnImagePixelSize'].iloc[0]
    
    # Create a copy to avoid modifying original dataframe
    df_scaled = df.copy()
    
    # Convert coordinates from pixels to Angstroms
    df_scaled['rlnCoordinateX'] = df['rlnCoordinateX'] * angpix
    df_scaled['rlnCoordinateY'] = df['rlnCoordinateY'] * angpix
    df_scaled['rlnCoordinateZ'] = df['rlnCoordinateZ'] * angpix
    
    # Compute medians on scaled coordinates
    tube_stats = df_scaled.groupby('rlnHelicalTubeID').agg({
        'rlnAngleRot': 'median',
        'rlnAngleTilt': 'median',
        'rlnAnglePsi': 'median',
        'rlnCoordinateX': 'median',
        'rlnCoordinateY': 'median',
        'rlnCoordinateZ': 'median',
        'rlnHelicalTubeID': 'count'  # Number of points per tube
    }).rename(columns={'rlnHelicalTubeID': 'n_points'})
    
    return tube_stats

def angular_difference(angle1, angle2):
    """Compute minimum angular difference considering periodicity."""
    diff = np.abs(angle1 - angle2)
    return np.minimum(diff, 360 - diff)

def classify_cilia_groups(tube_stats, n_cilia=None, tilt_psi_threshold=15, coord_threshold=100):
    """
    Classify tubes into cilia groups based on Tilt/Psi angles and coordinates.
    
    Parameters:
    -----------
    tube_stats : DataFrame with median values per tube
    n_cilia : int or None, expected number of cilia (if None, auto-detect)
    tilt_psi_threshold : float, angular difference threshold for Tilt/Psi (degrees)
    coord_threshold : float, spatial distance threshold for parallel cilia
    """
    n_tubes = len(tube_stats)
    tube_ids = tube_stats.index.astype(int).tolist()
    
    # Compute pairwise angular differences for Tilt and Psi
    tilt_vals = tube_stats['rlnAngleTilt'].values
    psi_vals = tube_stats['rlnAnglePsi'].values
    
    # Create distance matrix based on Tilt and Psi
    angular_dist = np.zeros((n_tubes, n_tubes))
    for i in range(n_tubes):
        for j in range(i+1, n_tubes):
            tilt_diff = angular_difference(tilt_vals[i], tilt_vals[j])
            psi_diff = angular_difference(psi_vals[i], psi_vals[j])
            # Combined angular distance
            angular_dist[i, j] = np.sqrt(tilt_diff**2 + psi_diff**2)
            angular_dist[j, i] = angular_dist[i, j]
    
    # If n_cilia is specified, use it directly
    if n_cilia is not None:
        print(f"Using specified number of cilia: {n_cilia}")
        
        if n_cilia == 1:
            cilia_labels = np.zeros(n_tubes, dtype=int)
        else:
            # Try angular clustering first
            clustering = AgglomerativeClustering(n_clusters=n_cilia, linkage='average')
            angle_labels = clustering.fit_predict(angular_dist)
            
            # Cilia that run the same way can't be told apart by their angles, and
            # angular clustering then splits off a tube or two
            unique, counts = np.unique(angle_labels, return_counts=True)
            if counts.min() < 3 or counts.max() / counts.min() > 5 or \
                    not _directions_differ(tube_stats, angle_labels, tilt_psi_threshold):
                print("Cilia run in similar directions, grouping by position...")
                coords = _positions_across(tube_stats)
                cilia_labels = _split_by_position(coords, n_cilia)
            else:
                cilia_labels = angle_labels
    else:
        # Auto-detect mode
        print("Auto-detecting number of cilia...")
        
        # Try to cluster based on angles first
        clustering = AgglomerativeClustering(n_clusters=None, 
                                             distance_threshold=tilt_psi_threshold*np.sqrt(2),
                                             linkage='average')
        
        if n_tubes > 1:
            angle_labels = clustering.fit_predict(angular_dist)
            n_angle_clusters = len(np.unique(angle_labels))
        else:
            angle_labels = np.array([0])
            n_angle_clusters = 1
        
        print(f"Angular clustering found {n_angle_clusters} potential cilia groups")
        
        # If angles suggest parallel cilia, use spatial clustering
        if n_angle_clusters == 1 and n_tubes > 9:
            print("Angles suggest parallel cilia or single cilium. Using spatial clustering...")
            coords = _positions_across(tube_stats)

            # Try clustering into 2 groups
            spatial_labels = _split_by_position(coords, 2)

            # Two halves of one cilium are closer together than two cilia can be
            unique, counts = np.unique(spatial_labels, return_counts=True)
            apart = np.linalg.norm(coords[spatial_labels == 0].mean(axis=0)
                                   - coords[spatial_labels == 1].mean(axis=0))
            if counts.min() >= 4 and apart > MIN_CILIA_DISTANCE:
                print(f"Spatial clustering: Group sizes = {counts}")
                cilia_labels = spatial_labels
            else:
                print("Spatial clustering suggests single cilium")
                cilia_labels = angle_labels
        else:
            cilia_labels = angle_labels
    
    # Create cilia group assignments
    cilia_groups = {}
    for tube_id, label in zip(tube_ids, cilia_labels):
        if label not in cilia_groups:
            cilia_groups[label] = []
        cilia_groups[label].append(tube_id)
    
    return cilia_groups, cilia_labels


def find_cilia(df, n_cilia=None, tilt_psi_threshold=10.0, coord_threshold=900.0):
    """
    Group tubes into cilia automatically.

    Returns:
        (cilia, strays): lists of tube IDs, the cilium with the most particles first.
    """
    stats = compute_tube_medians(df)
    if n_cilia is not None and n_cilia > len(stats):
        raise ValueError(f"{n_cilia} cilia were asked for, but there are only {len(stats)} tubes")
    if len(stats) == 1:
        return [], [int(stats.index[0])]
    groups, _ = classify_cilia_groups(stats, n_cilia, tilt_psi_threshold, coord_threshold)
    size = stats['n_points']
    groups = sorted((sorted(int(t) for t in tubes) for tubes in groups.values()),
                    key=lambda tubes: -size.loc[tubes].sum())
    cilia = [tubes for tubes in groups if len(tubes) >= MIN_TUBES]
    strays = sorted(t for tubes in groups if len(tubes) < MIN_TUBES for t in tubes)
    return cilia, strays


def cross_section(df, angpix):
    """
    Where each tube of one cilium crosses it.

    Returns:
        DataFrame indexed by tube ID with x (right) and y (up, towards the top of the
        tomogram) in Angstrom, as seen when looking along the direction the particles
        point. It is a true view, never mirrored.
    """
    coords = {t: g[COORD_COLUMNS].to_numpy(float) * angpix for t, g in df.groupby('rlnHelicalTubeID')}
    axes = _axes(df['rlnAngleTilt'], df['rlnAnglePsi'])
    # Tubes that point the other way don't cancel the rest: the majority decides
    side = np.where(axes @ axes[0] < 0, -1.0, 1.0)
    axis = (axes * side[:, None]).mean(axis=0) * (1.0 if side.sum() >= 0 else -1.0)
    axis /= np.linalg.norm(axis)
    right = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-3:
        right = np.cross(axis, [0.0, 1.0, 0.0])  # the cilium runs along Z
    right /= np.linalg.norm(right)
    up = np.cross(right, axis)

    along = {t: c @ axis for t, c in coords.items()}
    planes = np.arange(min(a.min() for a in along.values()),
                       max(a.max() for a in along.values()) + 1.0, 100.0)
    covered = np.array([[a.min() <= p <= a.max() for a in along.values()] for p in planes])
    counts = covered.sum(axis=1)
    best = np.flatnonzero(counts == counts.max())
    plane = planes[best[len(best) // 2]]  # the middle of where most tubes are present

    def crossing(tube, where):
        point = coords[tube][np.argmin(np.abs(along[tube] - where))]
        return np.array([point @ right, point @ up])

    places = {}
    present = [t for t, a in along.items() if a.min() <= plane <= a.max()]
    for tube, a in along.items():
        places[tube] = crossing(tube, plane)
        if tube not in present:
            # Cilia bend, so carry a short tube to the plane along the tubes beside it
            end = np.clip(plane, a.min(), a.max())
            beside = [t for t in present if along[t].min() <= end <= along[t].max()]
            if beside:
                places[tube] = crossing(tube, end) + np.mean(
                    [crossing(t, plane) - crossing(t, end) for t in beside], axis=0)
    return pd.DataFrame.from_dict(places, orient='index', columns=['x', 'y'])


def number_doublets(df, angpix, tube_1=None, reverse=False):
    """
    Number the doublets around one cilium.

    Pieces of a broken doublet, which lie in the same place, share a number.

    Args:
        df: Particles of one cilium.
        angpix: Pixel size in Angstroms.
        tube_1: Tube that becomes doublet 1. By default the first one clockwise from the
            top of the tomogram.
        reverse: Number counterclockwise instead of clockwise.

    Returns:
        (doublets, section): {tube ID: doublet number}, and the cross-section.
    """
    section = cross_section(df, angpix)
    if len(section) > 1:
        section['doublet'] = AgglomerativeClustering(
            n_clusters=None, distance_threshold=SAME_DOUBLET, linkage='average').fit_predict(
                section[['x', 'y']].to_numpy())
    else:
        section['doublet'] = 0
    middle = section.groupby('doublet')[['x', 'y']].mean()
    center = middle.mean()
    clockwise = np.degrees(np.arctan2(middle['x'] - center['x'], middle['y'] - center['y'])) % 360
    order = list(clockwise.sort_values(ascending=not reverse).index)
    if tube_1 is not None:
        start = order.index(section.loc[tube_1, 'doublet'])
        order = order[start:] + order[:start]
    section['doublet'] = section['doublet'].map({label: i for i, label in enumerate(order, 1)})
    return {int(t): int(n) for t, n in section['doublet'].items()}, section


def _rows_in_order(df):
    """Particles by tube, with the pieces of a joined-up doublet following each other."""
    parts = []
    for _, tube in df.groupby('rlnHelicalTubeID'):
        pieces = [p for _, p in tube.groupby('_original')]
        if len(pieces) > 1:
            longest = max(pieces, key=len)[COORD_COLUMNS].to_numpy(float)
            direction = longest[-1] - longest[0]
            pieces.sort(key=lambda p: float(np.mean(p[COORD_COLUMNS].to_numpy(float) @ direction)))
        parts.extend(pieces)
    return pd.concat(parts, ignore_index=True)


def apply_grouping(df, assignments, strays=(), keep_strays=True):
    """
    Give every tube its new ID.

    Adds rlnCiliaGroup: the number of the cilium, 0 for stray tubes.

    Args:
        assignments: {tube ID: (cilium, doublet)}.
        strays: Tubes that belong to no cilium.
        keep_strays: Keep strays, with IDs from 101, or leave them out.
    """
    new_ids = {t: ((c - 1) * IDS_PER_CILIUM + d, c) for t, (c, d) in assignments.items()}
    if keep_strays:
        new_ids.update({t: (FIRST_STRAY_ID + i, 0) for i, t in enumerate(sorted(strays))})
    out = df[df['rlnHelicalTubeID'].isin(list(new_ids))].copy()
    if out.empty:
        raise ValueError("no tubes are left after sorting")
    out['_original'] = out['rlnHelicalTubeID']
    out['rlnHelicalTubeID'] = out['_original'].map(lambda t: new_ids[t][0]).astype(int)
    out['rlnCiliaGroup'] = out['_original'].map(lambda t: new_ids[t][1]).astype(int)
    return _rows_in_order(out).drop(columns='_original')


# ----------------------------- Grouping files -----------------------------

def _anchors(df):
    """A point in the middle of each tube (pixels), to find the tube again."""
    return {str(int(tube_id)): [round(float(x), 3) for x in
                                tube[COORD_COLUMNS].to_numpy(float)[len(tube) // 2]]
            for tube_id, tube in df.groupby('rlnHelicalTubeID')}


def write_grouping(path, df, cilia, strays, method, status, note):
    """
    Save a grouping as JSON. It can be applied again with --manual.

    Args:
        df: The particles before sorting, whose tube IDs the file uses.
        cilia: One dict per cilium with tubes, doublet_order, tube_1 and reversed.
    """
    data = {'_metadata': {
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'method': method, 'status': status, 'note': note,
        'n_cilia': len(cilia), 'n_tubes': int(df['rlnHelicalTubeID'].nunique()),
        'tube_positions': _anchors(df)}}
    for number, cilium in enumerate(cilia, 1):
        data[f'cilium_{number}'] = cilium
    data['stray'] = list(strays)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Grouping saved to {path}")


def is_manual_grouping(path):
    """True if path is a grouping that was made by hand."""
    try:
        with open(path) as f:
            return json.load(f).get('_metadata', {}).get('method') == 'manual'
    except (OSError, ValueError, AttributeError):
        return False


def automatic_grouping_path(path):
    """Where to save an automatic grouping, so that it never replaces one made by hand."""
    if is_manual_grouping(path):
        return path[:-len('.json')] + '_auto.json'
    return path


def read_grouping(path):
    """
    Read a grouping file.

    Each "cilium_N" needs "tubes". "doublet_order" gives the number of each tube; several
    tubes may share one. Without it the tubes are numbered around the cilium, starting at
    "tube_1" and counterclockwise if "reversed" is true. "stray" lists the tubes that belong
    to no cilium.

    Returns:
        (cilia, strays, metadata)
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}")
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a grouping file")
    cilia, seen = {}, set()
    strays = [int(t) for t in data.get('stray', [])]
    for key, info in data.items():
        if key.startswith('_') or key == 'stray':
            continue
        number = key[len('cilium_'):] if key.startswith('cilium_') else ''
        if not number.isdigit() or int(number) < 1:
            raise ValueError(f"Invalid key '{key}': expected 'cilium_1', 'cilium_2', ... or 'stray'")
        if 'tubes' not in info:
            raise ValueError(f"Missing 'tubes' for {key}")
        cilium = dict(info, tubes=[int(t) for t in info['tubes']])
        if not cilium['tubes']:
            raise ValueError(f"{key} has no tubes")
        order = info.get('doublet_order')
        if order is not None:
            if len(order) != len(cilium['tubes']):
                raise ValueError(f"{key}: {len(cilium['tubes'])} tubes but {len(order)} "
                                 "numbers in doublet_order")
            if not all(1 <= n <= IDS_PER_CILIUM for n in order):
                raise ValueError(f"{key}: doublet numbers must be between 1 and {IDS_PER_CILIUM}")
        if info.get('tube_1') is not None and int(info['tube_1']) not in cilium['tubes']:
            raise ValueError(f"{key}: tube_1 is tube {info['tube_1']}, which isn't in this cilium")
        cilia[int(number)] = cilium
    for tube in strays + [t for c in cilia.values() for t in c['tubes']]:
        if tube in seen:
            raise ValueError(f"Tube {tube} is listed more than once")
        seen.add(tube)
    if not cilia:
        raise ValueError(f"{path} has no cilium")
    return cilia, strays, data.get('_metadata') or {}


def _find_tubes(df, metadata, angpix):
    """
    Which tube of df each tube of a grouping file is now, as {saved ID: ID in df or None}.

    Tubes are found by position, because IDs change when a list is sorted and saved.
    """
    coords = df[COORD_COLUMNS].to_numpy(float)
    ids = df['rlnHelicalTubeID'].to_numpy()
    found = {}
    for saved_id, point in metadata['tube_positions'].items():
        distance = np.linalg.norm(coords - np.asarray(point, float), axis=1) * angpix
        nearest = int(np.argmin(distance))
        found[int(saved_id)] = int(ids[nearest]) if distance[nearest] <= SAME_PLACE else None
    missing = set(int(t) for t in ids) - set(found.values())
    if missing:
        raise ValueError(f"The saved grouping doesn't cover tubes {sorted(missing)}")
    return found


def _translate(cilia, strays, found):
    """Rewrite a grouping in terms of the current tube IDs."""
    result, used = {}, {}
    for number, cilium in cilia.items():
        order = cilium.get('doublet_order') or [None] * len(cilium['tubes'])
        tubes = {}
        for saved_id, doublet in zip(cilium['tubes'], order):
            tube = found.get(saved_id)
            if tube is None:
                raise ValueError(f"Tube {saved_id} of the saved grouping is not in this file")
            if used.setdefault(tube, (number, doublet)) != (number, doublet):
                raise ValueError("The saved grouping doesn't match these tubes: "
                                 "they were changed after it was made")
            tubes[tube] = doublet
        new = dict(cilium, tubes=list(tubes))
        if cilium.get('doublet_order') is not None:
            new['doublet_order'] = list(tubes.values())
        if cilium.get('tube_1') is not None:
            new['tube_1'] = found.get(int(cilium['tube_1']))
        result[number] = new
    strays = sorted({found[t] for t in strays if found.get(t) is not None})
    if set(strays) & set(used):
        raise ValueError("The saved grouping doesn't match these tubes: "
                                 "they were changed after it was made")
    return result, strays


# ----------------------------- Plot -----------------------------

def fit_ellipse(x, y):
    """Least-squares ellipse through points, as a dict with center, axes and angle (radians)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5:
        raise ValueError("Not enough points to fit an ellipse")
    mx, my = x.mean(), y.mean()
    scale = max(np.ptp(x), np.ptp(y))
    u, v = (x - mx) / scale, (y - my) / scale
    (A, B, C, D, E), *_ = np.linalg.lstsq(
        np.column_stack([u**2, u * v, v**2, u, v]), -np.ones_like(u), rcond=None)
    if B**2 - 4 * A * C >= 0:
        raise ValueError("The points don't lie on an ellipse")
    center = np.linalg.solve([[2 * A, B], [B, 2 * C]], [-D, -E])
    level = A * center[0]**2 + B * center[0] * center[1] + C * center[1]**2 - 1
    values, vectors = np.linalg.eigh([[A, B / 2], [B / 2, C]])
    if np.any(level / values <= 0):
        raise ValueError("The points don't lie on an ellipse")
    axes = np.sqrt(level / values) * scale
    return {'x': mx + center[0] * scale, 'y': my + center[1] * scale,
            'a': axes[0], 'b': axes[1], 'angle': np.arctan2(vectors[1, 0], vectors[0, 0])}


def _ellipse_points(ellipse, num_points=200):
    t = np.linspace(0, 2 * np.pi, num_points)
    u, v = ellipse['a'] * np.cos(t), ellipse['b'] * np.sin(t)
    c, s = np.cos(ellipse['angle']), np.sin(ellipse['angle'])
    return ellipse['x'] + u * c - v * s, ellipse['y'] + u * s + v * c


def plot_cross_sections(sections, output_png, title=''):
    """
    Plot the tubes of each cilium with the fitted ellipse, one panel per cilium.

    Args:
        sections: One cross-section per cilium, in order around it, with columns x, y
            (Angstrom), label (text) and number (for the color).
    """
    # Draw without a display or the state that pyplot shares with ChimeraX
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10 * len(sections), 8.5), dpi=150, facecolor='white',
                    layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=12)
    for ax, section in zip(np.ravel(figure.subplots(1, len(sections))), sections):
        x, y = section['x'].to_numpy() / 10, section['y'].to_numpy() / 10
        points = ax.scatter(x, y, c=section['number'], cmap='viridis', s=100,
                            edgecolors='k', zorder=3)
        ax.plot(np.append(x, x[0]), np.append(y, y[0]), 'k-', alpha=0.5, zorder=1)
        for px, py, label in zip(x, y, section['label']):
            ax.annotate(label, (px, py), textcoords='offset points', xytext=(0, 10),
                        ha='center', fontsize=11, zorder=4)
        try:
            ellipse = fit_ellipse(x, y)
            ax.plot(*_ellipse_points(ellipse), 'r--', label='Fitted Ellipse', linewidth=2, zorder=2)
            long, short = max(ellipse['a'], ellipse['b']), min(ellipse['a'], ellipse['b'])
            ax.text(ellipse['x'], ellipse['y'], f"Distortion: {long / short:.2f}", fontsize=10,
                    ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            ax.legend(loc='upper right')
        except (ValueError, np.linalg.LinAlgError):
            pass  # too few tubes for an ellipse: show the positions alone
        ax.set_xlabel('X (nm)', fontsize=12)
        ax.set_ylabel('Y (nm)', fontsize=12)
        ax.set_title(section.attrs.get('title', ''), fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='datalim')
        ax.margins(0.1)
        figure.colorbar(points, ax=ax, label='Tube ID', ticks=sorted(section['number']))
    figure.savefig(output_png)


# ----------------------------- Main functions -----------------------------

def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _finish(df, cilia, strays, sections, keep_strays, method, export_json, out_png, title, problem=''):
    """Write the grouping, plot and sorted particles shared by automatic and manual sorting."""
    counts = [len(set(c['doublet_order'])) for c in cilia]
    parts = [f"{_plural(len(cilia), 'cilium') if len(cilia) == 1 else f'{len(cilia)} cilia'} "
             f"({', '.join(map(str, counts))} doublets)"] if cilia else []
    if strays:
        parts.append(_plural(len(strays), 'stray tube')
                     + ('' if keep_strays or problem else ' removed'))
    note = problem or '; '.join(parts)
    status = NEEDS_MANUAL if problem else SORTED
    if export_json:
        write_grouping(export_json, df, cilia, strays, method, status, note)
    if out_png and sections:
        plotted = []
        for number, (cilium, section) in enumerate(zip(cilia, sections), 1):
            doublets = dict(zip(cilium['tubes'], cilium['doublet_order']))
            section['doublet'] = [doublets[t] for t in section.index]
            # The pieces of a broken doublet make one point
            points = section.groupby('doublet')[['x', 'y']].mean().sort_index()
            if problem:
                tubes = [sorted(section.index[section['doublet'] == d]) for d in points.index]
                points['number'] = [t[0] for t in tubes]
                points['label'] = ['/'.join(map(str, t)) for t in tubes]
            else:
                points['number'] = (number - 1) * IDS_PER_CILIUM + points.index
                points['label'] = points['number'].astype(str)
            points.attrs['title'] = (
                f"Cilium {number}: Tube Positions and Ellipse Fit"
                + (" (not sorted, tube IDs unchanged)" if problem else ""))
            plotted.append(points)
        plot_cross_sections(plotted, out_png, title)
    print(f"[sort] {note}")
    if problem:
        return df
    assignments = {t: (number, d) for number, c in enumerate(cilia, 1)
                   for t, d in zip(c['tubes'], c['doublet_order'])}
    return apply_grouping(df, assignments, strays, keep_strays)


def group_and_sort(
    df: pd.DataFrame,
    angpix: float,
    n_cilia: Optional[int] = None,
    tilt_psi_threshold: float = 10,
    coord_threshold: float = 900,
    rot_threshold: float = 8,
    enforce_9_doublets: bool = False,
    fit_method: str = 'ellipse',
    out_png: Optional[str] = None,
    export_json: Optional[str] = None,
    keep_strays: bool = True,
    title: str = '',
) -> pd.DataFrame:
    """
    Group tubes into cilia automatically and number the doublets of each.

    The input comes back with its tube IDs unchanged if no cilium is found or one has more
    than 9 doublets. The grouping file then has the status 'needs_manual'.

    rot_threshold, enforce_9_doublets and fit_method are no longer used: the numbering
    follows from the positions of the tubes.
    """
    validate_dataframe(df, REQUIRED_COLUMNS)
    cilia_tubes, strays = find_cilia(df, n_cilia, tilt_psi_threshold, coord_threshold)
    cilia, sections, crowded = [], [], []
    for number, tubes in enumerate(cilia_tubes, 1):
        doublets, section = number_doublets(df[df['rlnHelicalTubeID'].isin(tubes)], angpix)
        n_doublets = max(doublets.values())
        if n_doublets > MAX_DOUBLETS:
            crowded.append(f"cilium {number} has {n_doublets} doublets")
        cilia.append({'tubes': tubes, 'doublet_order': [doublets[t] for t in tubes],
                      'tube_1': min(tubes, key=lambda t: (doublets[t], t)), 'reversed': False})
        sections.append(section)
    problem = ''
    if not cilia:
        problem = f"Needs manual sort: no group of at least {MIN_TUBES} tubes"
    elif crowded:
        problem = f"Needs manual sort: {' and '.join(crowded)}"
    return _finish(df, cilia, strays, sections, keep_strays, 'automatic', export_json, out_png,
                   title, problem)


def manual_group_and_sort(
    df: pd.DataFrame,
    manual_json: str,
    angpix: float,
    fit_method: str = 'ellipse',
    out_png: Optional[str] = None,
    export_json: Optional[str] = None,
    keep_strays: bool = True,
    title: str = '',
) -> pd.DataFrame:
    """Group and number tubes as a grouping file says. See read_grouping for the format."""
    validate_dataframe(df, REQUIRED_COLUMNS)
    cilia, strays, metadata = read_grouping(manual_json)
    if metadata.get('tube_positions'):
        cilia, strays = _translate(cilia, strays, _find_tubes(df, metadata, angpix))

    actual = set(int(t) for t in df['rlnHelicalTubeID'].unique())
    listed = set(strays) | {t for c in cilia.values() for t in c['tubes']}
    if listed - actual:
        raise ValueError(f"The grouping lists tubes that aren't in the data: {sorted(listed - actual)}")
    if actual - listed:
        raise ValueError(f"The grouping leaves out tubes {sorted(actual - listed)}: "
                         "put them in a cilium or under 'stray'")

    result, sections = [], []
    for position, number in enumerate(sorted(cilia), 1):
        cilium = cilia[number]
        tubes = cilium['tubes']
        reverse = bool(cilium.get('reversed', False))
        tube_1 = cilium.get('tube_1')
        doublets, section = number_doublets(
            df[df['rlnHelicalTubeID'].isin(tubes)], angpix, tube_1, reverse)
        if cilium.get('doublet_order') is not None:
            doublets = dict(zip(tubes, cilium['doublet_order']))
        elif max(doublets.values()) > MAX_DOUBLETS:
            raise ValueError(
                f"Cilium {position} has {max(doublets.values())} doublets, more than {MAX_DOUBLETS}. "
                "Leave out the tubes that don't belong to it, or join broken ones")
        result.append({'tubes': tubes, 'doublet_order': [doublets[t] for t in tubes],
                       'tube_1': tube_1 if tube_1 is not None
                       else min(tubes, key=lambda t: (doublets[t], t)),
                       'reversed': reverse})
        sections.append(section)
    return _finish(df, result, strays, sections, keep_strays, 'manual', export_json, out_png, title)
