#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare two particle lists: Intersect, Union and Difference.

Two particles are the same when they are in the same tomogram and no further apart
than a radius. A tomogram that the second list doesn't have is left unchanged. The result keeps the particles and columns of the first list (A):

- intersect: particles of A that have a particle of B within the radius
- union: all of A, plus the particles of B that have no particle of A within the radius
- difference: particles of A that have no particle of B within the radius

@Builab 2025
"""

import os
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

COORD_COLUMNS = ['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']
ACTIONS = ('intersect', 'union', 'difference')
DEFAULT_RADIUS = 40.0  # Angstrom

# Endings MTFit and template matching add to a tomogram's name
_PIXEL_SIZE_ENDING = re.compile(r'_\d+(\.\d+)?Apx$', re.IGNORECASE)
_FILE_ENDINGS = ('_particles', '_processed', '_fitted', '_cleaned', '_connected',
                 '_predicted', '_twisted', '_sorted', '_joined', '_intersect', '_union',
                 '_difference')


def tomogram_key(name):
    """A tomogram's name without folder, extension and pixel size: 'CCDC147C_010'."""
    name = os.path.splitext(os.path.basename(str(name)))[0] if str(name).endswith(
        ('.star', '.mrc', '.rec')) else os.path.basename(str(name))
    changed = True
    while changed:
        changed = False
        for ending in _FILE_ENDINGS:
            if name.endswith(ending) and name != ending:
                name, changed = name[:-len(ending)], True
        stripped = _PIXEL_SIZE_ENDING.sub('', name)
        if stripped != name and stripped:
            name, changed = stripped, True
    return name


def tomogram_keys(df, file_name=None):
    """The tomogram of each particle, from rlnTomoName, rlnMicrographName or the file name."""
    for column in ('rlnTomoName', 'rlnMicrographName'):
        if column in df.columns:
            return df[column].map(tomogram_key).to_numpy()
    if file_name is None:
        raise ValueError("The list has no tomogram name (rlnTomoName)")
    return np.full(len(df), tomogram_key(file_name), dtype=object)


def pixel_sizes(df, angpix):
    """Pixel size of each particle in Angstrom, from the list or else angpix."""
    for column in ('rlnImagePixelSize', 'rlnDetectorPixelSize'):
        if column in df.columns:
            return pd.to_numeric(df[column], errors='coerce').fillna(angpix).to_numpy(float)
    return np.full(len(df), float(angpix))


def set_operation(df_a, df_b, action, radius=DEFAULT_RADIUS, angpix=14.0,
                  name_a=None, name_b=None, pair=False):
    """
    Combine two particle lists.

    Args:
        df_a, df_b: The lists. df_b may hold particles of many tomograms; only those of
            A's tomograms are used.
        action: 'intersect', 'union' or 'difference'.
        radius: Angstrom.
        angpix: Pixel size for lists that don't state theirs.
        name_a, name_b: File names, for lists without a tomogram name.
        pair: If each list has one tomogram, compare them even if their names differ.

    Returns:
        (result, summary): the new list with A's columns, and counts as a dict.
    """
    if action not in ACTIONS:
        raise ValueError(f"Unknown action '{action}': use {', '.join(ACTIONS)}")
    if radius <= 0:
        raise ValueError("The radius must be more than 0")
    for df, which in ((df_a, 'first'), (df_b, 'second')):
        missing = [c for c in COORD_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"The {which} list has no {', '.join(missing)}")

    keys_a = tomogram_keys(df_a, name_a)
    keys_b = tomogram_keys(df_b, name_b) if len(df_b) else np.array([], dtype=object)
    if pair and len(pd.unique(keys_a)) == 1 and len(pd.unique(keys_b)) == 1:
        keys_b = np.full(len(df_b), keys_a[0], dtype=object)
    size_a = pixel_sizes(df_a, angpix)
    xyz_a = df_a[COORD_COLUMNS].to_numpy(float) * size_a[:, None]
    xyz_b = df_b[COORD_COLUMNS].to_numpy(float) * pixel_sizes(df_b, angpix)[:, None]

    # A particle of A with a particle of B close by, and the particles of B that have one
    a_near = np.zeros(len(df_a), bool)
    b_near = np.zeros(len(df_b), bool)
    matched = []
    for key in pd.unique(keys_a):
        in_a, in_b = np.flatnonzero(keys_a == key), np.flatnonzero(keys_b == key)
        if not len(in_b):
            continue
        matched.append(key)
        tree_b = cKDTree(xyz_b[in_b])
        a_near[in_a] = np.isfinite(tree_b.query(xyz_a[in_a], distance_upper_bound=radius)[0])
        b_near[in_b] = np.isfinite(
            cKDTree(xyz_a[in_a]).query(xyz_b[in_b], distance_upper_bound=radius)[0])

    summary = dict(action=action, radius=radius, particles_a=len(df_a),
                   tomograms=len(pd.unique(keys_a)), matched=len(matched), added=0, removed=0)
    # Tomograms the second list doesn't have are left as they are, and marked
    unmatched = ~np.isin(keys_a, matched)
    if action == 'intersect':
        result = df_a[a_near | unmatched]
    elif action == 'difference':
        result = df_a[~a_near]
    else:
        in_a_tomograms = np.isin(keys_b, list(matched))
        extra = _as_columns_of_a(df_a, keys_a, df_b[in_a_tomograms & ~b_near],
                                 keys_b[in_a_tomograms & ~b_near],
                                 xyz_b[in_a_tomograms & ~b_near])
        summary['added'] = len(extra)
        result = pd.concat([df_a, extra], ignore_index=True)
    if action != 'union':
        summary['removed'] = len(df_a) - len(result)
    return result.reset_index(drop=True), summary


def _as_columns_of_a(df_a, keys_a, extra, keys_extra, xyz_extra):
    """Particles of B written with A's columns, pixel size and tube numbering."""
    out = pd.DataFrame(index=range(len(extra)), columns=df_a.columns)
    if not len(extra):
        return out.astype(df_a.dtypes.to_dict())
    extra = extra.reset_index(drop=True)
    # Bookkeeping columns B lacks (tomogram name, pixel size, ...) come from A's
    # particles of the same tomogram
    first_of = {key: i for i, key in reversed(list(enumerate(keys_a)))}
    rows = [first_of[key] for key in keys_extra]
    for column in df_a.columns:
        if column in extra.columns:
            out[column] = extra[column].to_numpy()
        else:
            out[column] = df_a[column].to_numpy()[rows]
    size = pixel_sizes(df_a, 1.0)[rows]
    out[COORD_COLUMNS] = xyz_extra / size[:, None]
    for angle in ('rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi'):
        if angle in df_a.columns and angle not in extra.columns:
            out[angle] = 0.0

    if 'rlnHelicalTubeID' in df_a.columns:
        start = int(pd.to_numeric(df_a['rlnHelicalTubeID']).max()) + 1 if len(df_a) else 1
        if 'rlnHelicalTubeID' in extra.columns:
            # B's tubes follow A's, keeping B's order
            tubes = pd.unique(extra['rlnHelicalTubeID'])
            new_id = {tube: start + i for i, tube in enumerate(tubes)}
            out['rlnHelicalTubeID'] = extra['rlnHelicalTubeID'].map(new_id).to_numpy()
        else:
            out['rlnHelicalTubeID'] = start  # B has no tubes: its particles form one
    for column in df_a.columns:
        try:
            out[column] = out[column].astype(df_a[column].dtype)
        except (TypeError, ValueError):
            pass
    return out


def describe(summary):
    """One line about what was done, for the log and the results table."""
    if summary['matched'] == 0:
        return "No matching tomogram in the second list: unchanged"
    text = {'intersect': f"{summary['removed']} removed",
            'difference': f"{summary['removed']} removed",
            'union': f"{summary['added']} added"}[summary['action']]
    if summary['matched'] < summary['tomograms']:
        text += f"; {summary['tomograms'] - summary['matched']} tomogram(s) without a match"
    return text
