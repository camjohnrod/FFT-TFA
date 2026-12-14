"""Every figure a run saves, from plain arrays report.py hands it; plot appearance lives here only.
Each method has one look in every figure (method_styles).
"""

from typing import NamedTuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.colors
import matplotlib.lines
import matplotlib.patches
import matplotlib.transforms

## ------- Shared Style ------- ##

# Computer Modern throughout; ticks through mathtext, since cmr10 has no minus sign.
figure_style = {'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                'axes.formatter.use_mathtext': True, 'axes.formatter.useoffset': False, 'savefig.dpi': 200}

# Okabe–Ito colours (colour-blind safe) and dashes; the reference solid black underneath, TFA thin on top.
method_styles = {
    "Reference":   {'color': 'black', 'linestyle': '-', 'zorder': 0},
    "cFFT":        {'color': '#009E73', 'linestyle': (0, (6, 2, 1.5, 2)), 'zorder': 2},
    "SCA":         {'color': '#D55E00', 'linestyle': (0, (6, 1.5, 1.5, 1.5, 1.5, 1.5)), 'zorder': 2.5},
    "Spectral LS": {'color': '#0072B2', 'linestyle': (0, (1, 1.6)), 'dash_capstyle': 'round', 'zorder': 3},
    "TFA":         {'color': '#CC79A7', 'linestyle': (0, (5, 3)), 'linewidth': 1.4, 'zorder': 4},
}

load_path_style = {**figure_style, 'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 11,
                   'ytick.labelsize': 11, 'legend.fontsize': 12, 'lines.linewidth': 1.8, 'axes.spines.top': False,
                   'axes.spines.right': False}
legend_style = {'loc': 'outside upper center', 'frameon': False, 'handlelength': 3.2}
# A method's schemes in order: its colour, then darker (negative, mixed with black) or lighter shades.
scheme_shades = [0, -0.4, 0.45, -0.65]
scheme_markers = ['o', 's', '^', 'D']
legend_columns = 4

def get_method(label):
    """The method (or reference) of a label."""
    return next(method for method in method_styles if label.startswith(method))

def get_display_label(label):
    """² and ³ as math, which Computer Modern lacks."""
    return label.replace("²", "$^2$").replace("³", "$^3$")

def get_scheme_color(method, scheme_index):
    """A scheme's shade of its method's colour."""
    color = np.array(matplotlib.colors.to_rgb(method_styles[method]['color']))
    shade = scheme_shades[scheme_index % len(scheme_shades)]
    return tuple(color * (1 + shade) if shade < 0 else color + shade * (1 - color))

def get_line_styles(scheme_indices):
    """Each label's line style, in its scheme's colour."""
    return {label: {**method_styles[get_method(label)], 'color': get_scheme_color(get_method(label), index),
                    'label': get_display_label(label)} for label, index in scheme_indices.items()}

def plot_lines(axis, x_values, values_per_label, line_styles):
    """Each label's curve as far as it was solved, an x where it stopped."""
    for label, values in values_per_label.items():
        axis.plot(x_values[:len(values)], values, **line_styles[label])
        mark_method_failure(axis, x_values[1:], values[1:], len(values) - 1, line_styles[label]['color'])

def style_panel(axis, ylabel, x_locator):
    """A panel's label, ticks and grid."""
    axis.set_ylabel(ylabel)
    axis.xaxis.set_major_locator(x_locator)
    axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axis.grid(True, color='0.9', linewidth=0.8)
    axis.set_axisbelow(True)

def add_legend(figure, axis, columns=legend_columns):
    """One legend above the figure, wrapped to fit its width."""
    handles, labels = axis.get_legend_handles_labels()
    for column_count in range(min(len(handles), columns), 0, -1):
        legend = figure.legend(handles, labels, ncols=column_count, columnspacing=2.4, **legend_style)
        if column_count == 1 or legend.get_window_extent(figure.canvas.get_renderer()).width <= figure.bbox.width:
            return
        legend.remove()

def save_panel_figure(row_count, draw_panels, xlabel, plot_path):
    """Panels three to a row on a shared x axis, one legend above."""
    with plt.rc_context(load_path_style):
        figure, axes = plt.subplots(row_count, 3, squeeze=False, sharex=True, layout='constrained',
                                    figsize=(stress_strain_figure_width, 0.6 + stress_strain_row_height * row_count))
        figure.get_layout_engine().set(w_pad=0.12, h_pad=0.1)
        draw_panels(axes)
        figure.supxlabel(xlabel, fontsize=13)
        figure.align_ylabels(axes)
        add_legend(figure, axes.flat[0])
        figure.savefig(plot_path)
    plt.close(figure)

def mark_method_failure(axis, x_values, values, completed_step_count, color):
    """An x level with the last value, where a method gave up."""
    if completed_step_count >= len(x_values) or completed_step_count == 0:
        return
    axis.plot(x_values[completed_step_count], values[completed_step_count - 1], marker='x', markersize=9,
              markeredgewidth=2, color=color, linestyle='none', clip_on=False, zorder=5)

## ------- Stress-Strain Curves ------- ##

macro_strain_component_labels = [r"$\bar{\varepsilon}_{11}$", r"$\bar{\varepsilon}_{22}$", r"$\bar{\varepsilon}_{33}$",
                                 r"$\bar{\gamma}_{12}$", r"$\bar{\gamma}_{23}$", r"$\bar{\gamma}_{13}$"]
# Normal stresses on top, shears below: (Voigt component, subscript).
stress_panel_rows = [[(0, "11"), (1, "22"), (2, "33")], [(4, "23"), (5, "13"), (3, "12")]]
# Below this share of the largest stress, a component counts as zero.
zero_stress_fraction = 1e-4
stress_strain_figure_width = 11
stress_strain_row_height = 2.7

def get_load_axis(applied_macro_strain):
    """The x axis and its label: the strain (%) for one loaded component, the load factor along one direction, or
    the load step."""
    strains = np.vstack([np.zeros(6), applied_macro_strain])
    if np.linalg.matrix_rank(applied_macro_strain) > 1:
        return np.arange(len(strains)), "Load step"
    max_macro_strain = applied_macro_strain[np.linalg.norm(applied_macro_strain, axis=1).argmax()]
    loaded_components = np.flatnonzero(max_macro_strain)
    if len(loaded_components) == 1:
        component = loaded_components[0]
        return 100 * strains[:, component], f"{macro_strain_component_labels[component]} (%)"
    largest_component = np.abs(max_macro_strain).argmax()
    max_strain_description = ",  ".join(f"{macro_strain_component_labels[component]} = "
                                        f"{100 * max_macro_strain[component]:g} %" for component in loaded_components)
    return (strains[:, largest_component] / max_macro_strain[largest_component],
            r"Load factor $t$,   $\bar{\varepsilon} = t\,\bar{\varepsilon}_{\max}$,   $\bar{\varepsilon}_{\max}$:  "
            + max_strain_description)

def plot_stress_strain(stress_MPa_per_method, completed_step_count_per_method, applied_macro_strain, scheme_indices,
                       plot_path):
    """Macroscopic stress (MPa) against applied strain, one panel per component; all-zero rows left out, a zero panel
    shows "0"."""
    load_axis, load_axis_label = get_load_axis(applied_macro_strain)
    line_styles = get_line_styles({label: scheme_indices[label] for label in stress_MPa_per_method})
    solved_stress_MPa = {method: np.vstack([np.zeros(6), stress[:completed_step_count_per_method[method]]])
                         for method, stress in stress_MPa_per_method.items()}
    largest_stress = max(np.abs(stress).max() for stress in solved_stress_MPa.values())

    def is_zero(components):
        return all(np.abs(stress[:, components]).max() < zero_stress_fraction * largest_stress
                   for stress in solved_stress_MPa.values())

    panel_rows = [row for row in stress_panel_rows if not is_zero([component for component, _ in row])]

    def draw_panels(axes):
        for axis, (component, subscript) in zip(axes.flat, [panel for row in panel_rows for panel in row]):
            style_panel(axis, rf"$\bar{{\sigma}}_{{{subscript}}}$ (MPa)",
                        matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
            if is_zero([component]):
                axis.grid(False)
                axis.text(0.5, 0.5, "0", transform=axis.transAxes, ha='center', va='center', fontsize=20, color='0.6')
                axis.set_yticks([])
                axis.spines['left'].set_color('0.8')
                continue
            plot_lines(axis, load_axis, {label: stress[:, component] for label, stress in solved_stress_MPa.items()},
                       line_styles)

    save_panel_figure(len(panel_rows), draw_panels, load_axis_label, plot_path)

## ------- Error Against Time ------- ##

# Where a point's label may go, tried in order: (dx, dy in points, alignments).
point_label_places = [(6, 5, 'left', 'bottom'), (6, -5, 'left', 'top'), (-6, 5, 'right', 'bottom'),
                      (-6, -5, 'right', 'top')]
error_marker_size = 6

def label_points(figure, axis, points, marker_size):
    """Labels each point (label, x, y) at the first place inside the axes that overlaps nothing; a label that fits
    nowhere is left out. Call it once the layout is final."""
    renderer = figure.canvas.get_renderer()
    half_marker = renderer.points_to_pixels(marker_size) / 2
    centres = axis.transData.transform([(x, y) for _, x, y in points])
    occupied = [matplotlib.transforms.Bbox.from_extents(cx - half_marker, cy - half_marker, cx + half_marker,
                                                        cy + half_marker) for cx, cy in centres]
    frame = axis.get_window_extent(renderer)
    for label, x, y in points:
        for dx, dy, horizontal, vertical in point_label_places:
            text = axis.annotate(get_display_label(label), (x, y), textcoords='offset points', xytext=(dx, dy),
                                 ha=horizontal, va=vertical, fontsize=11, color='0.25')
            text.set_in_layout(False)
            box = text.get_window_extent(renderer)
            is_inside = frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1
            if is_inside and not any(box.overlaps(other) for other in occupied):
                occupied.append(box)
                break
            text.remove()

def plot_error_against_time(schemes, panel_titles, plot_path):
    """Relative error (%) against online time, one panel per turning point, one line per scheme. schemes: dicts of
    method, index, name and points (label, seconds, errors)."""
    with plt.rc_context(load_path_style):
        figure, axes = plt.subplots(1, len(panel_titles), squeeze=False, layout='constrained',
                                    figsize=(7, 5) if len(panel_titles) == 1 else (6 * len(panel_titles), 5))
        panel_points = []
        for panel, (axis, title) in enumerate(zip(axes.flat, panel_titles)):
            ends, middles = [], []    # coarsest and finest points labelled first
            for scheme in schemes:
                style = method_styles[scheme["method"]]
                point_labels, seconds, errors = zip(*scheme["points"])
                panel_errors = [error[panel] for error in errors]
                axis.plot(seconds, panel_errors, marker=scheme_markers[scheme["index"] % len(scheme_markers)],
                          markersize=error_marker_size, color=get_scheme_color(scheme["method"], scheme["index"]),
                          linestyle=style['linestyle'], label=get_display_label(scheme["name"]))
                points = list(zip(point_labels, seconds, panel_errors))
                ends += [points[-1], points[0]] if len(points) > 1 else points
                middles += points[1:-1]
            panel_points.append(ends + middles)
            axis.set_xscale('log')
            axis.set_yscale('log')
            for log_axis in (axis.xaxis, axis.yaxis):
                log_axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
                log_axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
                log_axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axis.set_title(title, fontsize=13)
            axis.set_xlabel("Online time (s)")
            axis.grid(True, which='both', color='0.92', linewidth=0.8)
            axis.set_axisbelow(True)
        axes[0, 0].set_ylabel(r"$\|\bar\sigma - \bar\sigma^{\mathrm{ref}}\| \,/\, \|\bar\sigma^{\mathrm{ref}}\|$ (%)")
        add_legend(figure, axes[0, 0], columns=2 if len(panel_titles) == 1 else 3)
        figure.canvas.draw()     # settle the layout before placing labels
        for axis, points in zip(axes.flat, panel_points):
            label_points(figure, axis, points, error_marker_size)
        figure.savefig(plot_path)
    plt.close(figure)

## ------- Cross Sections ------- ##

cross_section_style = {**figure_style, 'font.size': 12, 'axes.titlesize': 13}
cross_section_panel_size = 4.2
cross_section_legend_row_height = 0.3    # inches per legend row

# k-means clusters: matrix ones in lightened tab20 colours (no greys), inclusion ones in greys.
grey_tolerance = 0.1
matrix_cluster_colors = np.array([color for color in plt.cm.tab20.colors[::2] + plt.cm.tab20.colors[1::2]
                                  + plt.cm.tab20b.colors + plt.cm.tab20c.colors
                                  if max(color) - min(color) > grey_tolerance])
cluster_color_lightening = 0.25
inclusion_cluster_greys = (0.62, 0.48, 0.76)

class CellMap(NamedTuple):
    """One entry's discretization: boundaries maps each kind of line (boundary_styles) to ids, drawn where neighbours
    differ; fill_cluster_ids colours clusters in, or None for phases only."""
    title: str
    settings: str
    boundaries: dict
    element_phase: np.ndarray
    fill_cluster_ids: np.ndarray = None

# Drawn in this order: voxels, clusters, partitions on top.
boundary_styles = {
    "voxel":     {'label': "voxel", 'color': '0.62', 'linewidth': 0.3},
    "cluster":   {'label': "cluster: uniform eigenstrain", 'color': '0.2', 'linewidth': 0.5},
    "partition": {'label': "partition: FFT cell", 'color': 'black', 'linewidth': 1.2},
}
frame_style = {'color': '0.1', 'linewidth': 0.8}
phase_colors = ['0.92', '0.62']                                    # matrix, inclusion
section_outline_style = {'edgecolor': '0.2', 'linewidth': 0.5}    # the inclusion's outline on the exact section

class Section(NamedTuple):
    """The inclusion's exact cut at mid-thickness (cell.get_section_shapes): circles (x, y, radius) and bands
    (x from, x to), in fractions of the side."""
    title: str
    settings: str
    circles: np.ndarray
    bands: np.ndarray

def get_runs(rows, columns):
    """Edges (row, column), sorted, merged into straight runs: (row, first, stop)."""
    if len(rows) == 0:
        return rows, columns, columns
    breaks = np.flatnonzero((np.diff(rows) != 0) | (np.diff(columns) != 1)) + 1
    firsts = np.concatenate(([0], breaks))
    lasts = np.concatenate((breaks, [len(rows)])) - 1
    return rows[firsts], columns[firsts], columns[lasts] + 1

def draw_boundaries(axis, ids, style):
    """A line along every inner edge whose two sides have different ids, one per straight run."""
    edge_length = 1 / ids.shape[0]
    line_style = {key: value for key, value in style.items() if key != 'label'}
    rows, firsts, stops = get_runs(*np.nonzero(ids[1:] != ids[:-1]))
    axis.hlines((rows + 1) * edge_length, firsts * edge_length, stops * edge_length, **line_style)
    columns, firsts, stops = get_runs(*np.nonzero((ids[:, 1:] != ids[:, :-1]).T))
    axis.vlines((columns + 1) * edge_length, firsts * edge_length, stops * edge_length, **line_style)

def get_cluster_image(cluster_ids, element_phase):
    """Every element in its cluster's colour."""
    colors = np.zeros((cluster_ids.max() + 1, 3))
    matrix_clusters = np.unique(cluster_ids[element_phase == 0])
    inclusion_clusters = np.unique(cluster_ids[element_phase == 1])
    matrix_colors = matrix_cluster_colors[np.arange(len(matrix_clusters)) % len(matrix_cluster_colors)]
    colors[matrix_clusters] = matrix_colors + cluster_color_lightening * (1 - matrix_colors)
    colors[inclusion_clusters] = np.array(inclusion_cluster_greys)[np.arange(len(inclusion_clusters))
                                                                   % len(inclusion_cluster_greys), None]
    return colors[cluster_ids]

def draw_section(axis, section):
    """The exact section: the inclusion's circles and bands on the matrix, cut off at the frame."""
    frame = matplotlib.patches.Rectangle((0, 0), 1, 1, facecolor=phase_colors[0], edgecolor='none')
    axis.add_patch(frame)
    inclusion_style = {'facecolor': phase_colors[1], **section_outline_style}
    patches = ([matplotlib.patches.Circle((x, y), radius, **inclusion_style) for x, y, radius in section.circles]
               + [matplotlib.patches.Rectangle((start, 0), stop - start, 1, **inclusion_style)
                  for start, stop in section.bands])
    for patch in patches:
        axis.add_patch(patch)
        patch.set_clip_path(frame)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect('equal')

def plot_cross_section(cell_maps, plot_path, section=None):
    """The exact section first, if given, then one panel per entry, phases or clusters with boundaries on top; one
    legend below."""
    used_kinds = [kind for kind in boundary_styles if any(kind in cell_map.boundaries for cell_map in cell_maps)]
    panels = ([section] if section is not None else []) + list(cell_maps)
    legend_columns = len(used_kinds) if len(panels) > 1 else 1
    legend_rows = -(-len(used_kinds) // legend_columns)
    figure_height = cross_section_panel_size + 0.6 + cross_section_legend_row_height * legend_rows
    with plt.rc_context(cross_section_style):
        figure, axes = plt.subplots(1, len(panels), squeeze=False, layout='constrained',
                                    figsize=(cross_section_panel_size * len(panels), figure_height))
        for axis, panel in zip(axes[0], panels):
            axis.set_title(f"{get_display_label(panel.title)}\n{panel.settings}")
            axis.set_axis_off()
            axis.set_anchor('S')
            axis.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], zorder=3, **frame_style)
        if section is not None:
            draw_section(axes[0, 0], section)
        for axis, cell_map in zip(axes[0, len(panels) - len(cell_maps):], cell_maps):
            phase = cell_map.element_phase
            if cell_map.fill_cluster_ids is None:
                axis.imshow(phase, cmap=matplotlib.colors.ListedColormap(phase_colors), vmin=0,
                            vmax=1, origin='lower', extent=(0, 1, 0, 1))
            else:
                axis.imshow(get_cluster_image(cell_map.fill_cluster_ids, phase), origin='lower',
                            extent=(0, 1, 0, 1))
            for kind in boundary_styles:
                if kind in cell_map.boundaries:
                    draw_boundaries(axis, cell_map.boundaries[kind], boundary_styles[kind])
        handles = [matplotlib.lines.Line2D([], [], **boundary_styles[kind]) for kind in used_kinds]
        figure.legend(handles=handles, loc='outside lower center', ncols=legend_columns, frameon=False,
                      handlelength=3)
        figure.savefig(plot_path)
    plt.close(figure)

## ------- Field Maps (von Mises Stress, Plastic Strain) ------- ##

field_map_style = {**figure_style, 'font.size': 13, 'axes.titlesize': 15, 'figure.titlesize': 14}
field_map_panel_size = 4.2
field_map_colormap = 'jet'
field_map_hidden_color = '0.8'    # NaN elements, such as a hidden inclusion

class FieldMap(NamedTuple):
    """One entry's map on its own element grid."""
    title: str
    values: np.ndarray

def plot_field_maps(field_maps, label, title, value_min, value_max, plot_path):
    """One map per entry on one colour scale; the bar's ends point out where a map goes beyond it."""
    with plt.rc_context(field_map_style):
        figure, axes = plt.subplots(1, len(field_maps), squeeze=False, layout='constrained',
                                    figsize=(field_map_panel_size * len(field_maps) + 1.2, field_map_panel_size))
        limits = {'vmin': value_min, 'vmax': value_max}
        below = any(np.nanmin(field_map.values) < value_min for field_map in field_maps)
        above = any(np.nanmax(field_map.values) > value_max for field_map in field_maps)
        extend = {(False, False): 'neither', (True, False): 'min', (False, True): 'max', (True, True): 'both'}
        colormap = plt.get_cmap(field_map_colormap).with_extremes(bad=field_map_hidden_color)
        for axis, field_map in zip(axes[0], field_maps):
            image = axis.imshow(field_map.values, origin='lower', extent=(0, 1, 0, 1), cmap=colormap, **limits)
            axis.set_title(get_display_label(field_map.title))
            axis.set_axis_off()
        figure.colorbar(image, ax=axes[0], label=label, shrink=0.85, extend=extend[below, above])
        figure.suptitle(title, color='0.3')
        figure.savefig(plot_path)
    plt.close(figure)
