#!/usr/bin/env python3
"""
Diagnostic plot of predicted angles.

@Builab 2025
"""

import numpy as np
import pandas as pd

from .predict import (
    ANGLE_COLUMNS, COORD_COLUMNS, DEFAULT_LCC_KEEP_PERCENT, DEFAULT_MAPPING_RADIUS,
    _line_tangents, _tilt_psi_to_unit_vector, match_picks_to_tubes)

TUBES_PER_ROW = 3
MIN_SPAN = {'Psi': 20.0, 'Rot': 40.0}  # smallest vertical range of a panel, in degrees

LINE_COLOR = '#257de0'
USED_COLOR = '#666666'
UNUSED_COLOR = '#c9c9c9'
TEXT_COLOR = '#191919'
MUTED_COLOR = '#666666'


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def plot_predicted_angles(
    df: pd.DataFrame,
    df_picks: pd.DataFrame,
    angpix: float,
    output_png: str,
    title: str = '',
    neighbor_radius: float = DEFAULT_MAPPING_RADIUS,
    lcc_keep_percent: float = DEFAULT_LCC_KEEP_PERCENT,
) -> None:
    """
    Plot Psi and Rot along every tube, with the original picks behind them.

    Only picks facing the same way as the tube are drawn. Reversed ones are 180 degrees
    off in Psi, and their Rot means nothing for the tube; they count in the percentage
    above each tube. All Psi panels cover the same range, and so do all Rot panels.

    Args:
        df: Predicted tubes, particles in order along each tube.
        df_picks: Original template-matching picks.
        angpix: Pixel size in Angstroms.
        output_png: File to write.
        title: Heading of the figure.
        neighbor_radius, lcc_keep_percent: As used for the prediction.
    """
    # Draw without a display or the state that pyplot shares with ChimeraX
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    df = df.reset_index(drop=True)
    all_picks = match_picks_to_tubes(df, df_picks, angpix, neighbor_radius, 100.0)
    used_picks = match_picks_to_tubes(df, df_picks, angpix, neighbor_radius, lcc_keep_percent)
    pick_psi = df_picks['rlnAnglePsi'].to_numpy(dtype=float)

    tubes = []
    for tube_id, tube in df.groupby('rlnHelicalTubeID'):
        coords = tube[COORD_COLUMNS].to_numpy(dtype=float) * angpix
        steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        position = np.concatenate([[0.0], np.cumsum(steps)])
        rot, tilt, psi = tube[ANGLE_COLUMNS].to_numpy(dtype=float).T
        sign = 1
        if len(tube) > 1:
            axes = _tilt_psi_to_unit_vector(tilt, psi)
            sign = 1 if np.sum(axes * _line_tangents(coords)) >= 0 else -1
        curves = {'Psi': np.degrees(np.unwrap(np.radians(psi))),
                  'Rot': np.degrees(np.unwrap(np.radians(rot)))}

        picks = all_picks.get(tube_id)
        used = used_picks.get(tube_id)
        points, agree = {}, None
        if picks is not None:
            agree = np.average(used['agreement'] * sign > 0, weights=used['weight'])
            facing = picks[picks['agreement'] * sign > 0]
            is_used = facing.index.isin(used.index)
            values = {'Psi': pick_psi[facing.index],
                      'Rot': facing['rot_along' if sign > 0 else 'rot_against'].to_numpy()}
            for name, curve in curves.items():
                # Show each pick on the turn (+-360) closest to the line
                near = np.interp(facing['position'], position, curve)
                points[name] = (facing['position'].to_numpy(),
                                near + _wrap(values[name] - near), is_used)
        tubes.append((tube_id, position, curves, points, agree))

    if not tubes:
        raise ValueError("there are no tubes to plot")

    span = {name: max([minimum] + [np.ptp(t[2][name]) * 1.3 for t in tubes])
            for name, minimum in MIN_SPAN.items()}

    columns = min(TUBES_PER_ROW, len(tubes))
    rows = int(np.ceil(len(tubes) / columns))
    height = 1.1 + 4.0 * rows
    figure = Figure(figsize=(4.8 * columns, height), dpi=110, facecolor='white')
    FigureCanvasAgg(figure)
    outer = figure.add_gridspec(rows, columns, left=0.62 / (4.8 * columns), right=0.985,
                                top=1 - 1.15 / height, bottom=0.55 / height,
                                hspace=0.30, wspace=0.20)
    handles = {}
    for number, (tube_id, position, curves, points, agree) in enumerate(tubes):
        inner = outer[number // columns, number % columns].subgridspec(2, 1, hspace=0.10)
        for k, name in enumerate(('Psi', 'Rot')):
            ax = figure.add_subplot(inner[k])
            middle = (curves[name].max() + curves[name].min()) / 2
            low, high = middle - span[name] / 2, middle + span[name] / 2
            if name in points:
                x, y, is_used = points[name]
                for mask, color, label in (
                        (~is_used, UNUSED_COLOR, 'Other picks (not used)'),
                        (is_used, USED_COLOR, 'Best-scoring picks')):
                    handles[label] = ax.scatter(x[mask] / 10, y[mask], s=9, color=color,
                                                linewidths=0, label=label)
                outside = int(((y < low) | (y > high)).sum())
                if outside:
                    ax.text(0.985, 0.05, f'{outside} picks outside', transform=ax.transAxes,
                            ha='right', fontsize=8, color=MUTED_COLOR)
            handles['Predicted'], = ax.plot(
                position / 10, curves[name], color=LINE_COLOR, linewidth=2, label='Predicted')
            ax.set_ylim(low, high)
            ax.set_ylabel(f'{name} (°)', fontsize=9, color=MUTED_COLOR)
            ax.tick_params(labelsize=8, colors=MUTED_COLOR, labelbottom=(k == 1))
            ax.grid(color='#e6e6e6', linewidth=0.7)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color('#bbbbbb')
            if k == 0:
                note = 'no picks nearby' if agree is None else f'{agree:.0%} agree on direction'
                ax.set_title(f'Tube {tube_id}', loc='left', fontsize=10, fontweight='bold',
                             color=TEXT_COLOR)
                ax.set_title(f'{len(position)} particles, {note}', loc='right', fontsize=8.5,
                             color=MUTED_COLOR)
            else:
                ax.set_xlabel('Position along the tube (nm)', fontsize=8.5, color=MUTED_COLOR)

    left = 0.12 / (4.8 * columns)
    title_size = min(13.0, 4.5 * columns * 72 / (0.62 * max(len(title), 1)))  # fit one line
    figure.text(left, 1 - 0.32 / height, title, fontsize=title_size, fontweight='bold', color=TEXT_COLOR)
    labels = [l for l in ('Predicted', 'Best-scoring picks', 'Other picks (not used)')
              if l in handles]
    figure.legend([handles[l] for l in labels], labels, loc='center left', ncol=len(labels),
                  bbox_to_anchor=(left, 1 - 0.62 / height), frameon=False, fontsize=9,
                  markerscale=2, borderpad=0, handletextpad=0.5)
    figure.savefig(output_png)
