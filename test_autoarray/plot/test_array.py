"""
Overlays drawn by ``plot_array`` must stay registered to the raster whatever the
``visualize/general.yaml -> general -> imshow_origin`` config is (PyAutoArray#565).

The checks are origin-agnostic: they read the drawn overlay coordinates back off
the axes and map them through the rendered image's own extent and origin to the
pixel they land on, which must be a bright pixel of an off-centre block.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from autonerves import conf

import autoarray as aa
import autoarray.plot as aplt


def _bright_block_array():
    values = np.zeros((50, 50))
    values[10:14, 23:27] = 1.0
    return aa.Array2D.no_mask(values=values, pixel_scales=0.1)


def _native_grid(array):
    return np.asarray(array.mask.derive_grid.all_false.native)


def _pixel_value_under(ax, draw_x, draw_y):
    image = ax.images[0]
    data = np.asarray(image.get_array())
    xmin, xmax, ymin, ymax = image.get_extent()
    ny, nx = data.shape[:2]

    col = int((draw_x - xmin) / (xmax - xmin) * nx)
    frac = (draw_y - ymin) / (ymax - ymin)
    row = int((1.0 - frac) * ny) if image.origin == "upper" else int(frac * ny)

    return data[row, col]


@pytest.fixture(name="imshow_origin")
def make_imshow_origin(request):
    general = conf.instance["visualize"]["general"]["general"]
    original = general["imshow_origin"]
    try:
        general["imshow_origin"] = request.param
        yield request.param
    finally:
        general["imshow_origin"] = original


@pytest.mark.parametrize("imshow_origin", ["upper", "lower"], indirect=True)
def test__plot_array__positions_marker_lands_on_block(imshow_origin):
    array = _bright_block_array()
    grid = _native_grid(array)
    y, x = float(grid[12, 25, 0]), float(grid[12, 25, 1])

    fig, ax = plt.subplots()
    try:
        aplt.plot_array(array=array, positions=aa.Grid2DIrregular([(y, x)]), ax=ax)

        assert ax.images[0].origin == imshow_origin

        # The positions scatter is the only s=20, zorder=5 collection (the auto
        # mask-edge scatter is s=1).
        positions = [
            c
            for c in ax.collections
            if c.get_zorder() == 5 and np.allclose(c.get_sizes(), 20)
        ]
        assert len(positions) == 1
        draw_x, draw_y = positions[0].get_offsets()[0]

        assert _pixel_value_under(ax, float(draw_x), float(draw_y)) == 1.0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("imshow_origin", ["upper", "lower"], indirect=True)
def test__plot_array__lines_vertices_land_on_block(imshow_origin):
    array = _bright_block_array()
    grid = _native_grid(array)

    # An asymmetric polyline whose every vertex sits on a bright pixel.
    pixels = [(10, 23), (13, 24), (11, 26)]
    line = np.array([[grid[r, c, 0], grid[r, c, 1]] for r, c in pixels])

    fig, ax = plt.subplots()
    try:
        aplt.plot_array(array=array, lines=[line], ax=ax)

        assert ax.images[0].origin == imshow_origin

        xy = ax.lines[-1].get_xydata()
        assert xy.shape == (3, 2)

        for draw_x, draw_y in xy:
            assert _pixel_value_under(ax, float(draw_x), float(draw_y)) == 1.0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("imshow_origin", ["upper", "lower"], indirect=True)
def test__plot_inversion_reconstruction__uniform_mesh_grid_lands_on_pixel(
    imshow_origin, rectangular_mapper_7x7_3x3
):
    mapper = rectangular_mapper_7x7_3x3

    # One off-centre bright source pixel (row 0, column 1 of the 3x3 mesh).
    pixel_values = np.zeros(9)
    pixel_values[1] = 1.0

    mesh = aa.Array2D.no_mask(
        values=np.zeros(mapper.mesh_geometry.shape),
        pixel_scales=mapper.mesh_geometry.pixel_scales,
        origin=mapper.mesh_geometry.origin,
    )
    y, x = _native_grid(mesh)[0, 1]

    fig, ax = plt.subplots()
    try:
        aplt.plot_inversion_reconstruction(
            pixel_values=pixel_values,
            mapper=mapper,
            grid=np.array([[y, x]]),
            zoom_to_brightest=False,
            ax=ax,
        )

        assert ax.images[0].origin == imshow_origin

        draw_x, draw_y = ax.collections[-1].get_offsets()[0]

        assert _pixel_value_under(ax, float(draw_x), float(draw_y)) == 1.0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("imshow_origin", ["upper", "lower"], indirect=True)
def test__plot_array__mask_edge_is_contoured_on_pixel_boundary(imshow_origin):
    mask = aa.Mask2D.all_false(shape_native=(10, 10), pixel_scales=0.1)
    mask[3, 3] = True
    array = aa.Array2D(values=np.ones((10, 10)), mask=mask)

    fig, ax = plt.subplots()
    try:
        aplt.plot_array(array=array, ax=ax)

        # The auto-derived mask edge is two contour sets (white halo under
        # black), never the legacy one-dot-per-edge-pixel scatter (s=1).
        assert not [
            c
            for c in ax.collections
            if hasattr(c, "get_sizes") and np.allclose(c.get_sizes(), 1)
        ]
        contours = [c for c in ax.collections if type(c).__name__ == "QuadContourSet"]
        assert len(contours) == 2

        # A single masked pixel is outlined as the diamond through its edge
        # midpoints: the contour is registered to the pixel grid. Under
        # origin="lower" the raster is reflected (PyAutoArray#565), so the
        # expected centre reflects within the extent the same way.
        grid = _native_grid(array)
        y_c, x_c = float(grid[3, 3, 0]), float(grid[3, 3, 1])
        if imshow_origin == "lower":
            xmin, xmax, ymin, ymax = ax.images[0].get_extent()
            y_c = (ymin + ymax) - y_c
        expected = {
            (round(x_c + dx, 6), round(y_c + dy, 6))
            for dx, dy in ((0.05, 0.0), (0.0, 0.05), (-0.05, 0.0), (0.0, -0.05))
        }
        verts = {
            (round(v[0], 6), round(v[1], 6))
            for c in contours
            for p in c.get_paths()
            for v in p.vertices
        }
        assert verts == expected
    finally:
        plt.close(fig)


@pytest.mark.parametrize("imshow_origin", ["upper", "lower"], indirect=True)
def test__plot_array__explicit_boolean_mask_is_contoured(imshow_origin):
    values = np.ones((10, 10))
    mask = np.zeros((10, 10), dtype=bool)
    mask[3, 3] = True

    fig, ax = plt.subplots()
    try:
        aplt.plot_array(array=values, mask=mask, ax=ax)

        contours = [c for c in ax.collections if type(c).__name__ == "QuadContourSet"]
        assert len(contours) == 2

        # extent=None (pixel-index raster): the constructed pixel frame
        # registers the contour to imshow under either origin.
        verts = {
            (round(v[0], 6), round(v[1], 6))
            for c in contours
            for p in c.get_paths()
            for v in p.vertices
        }
        assert verts == {(3.5, 3.0), (3.0, 3.5), (2.5, 3.0), (3.0, 2.5)}
    finally:
        plt.close(fig)


def test__plot_array__legacy_mask_coordinates_still_scatter():
    array = _bright_block_array()
    coords = np.array([[0.15, -0.15], [0.25, -0.25]])

    fig, ax = plt.subplots()
    try:
        aplt.plot_array(array=array, mask=coords, ax=ax)

        scatters = [
            c
            for c in ax.collections
            if hasattr(c, "get_sizes") and np.allclose(c.get_sizes(), 1)
        ]
        assert len(scatters) == 1
        assert not [c for c in ax.collections if type(c).__name__ == "QuadContourSet"]
    finally:
        plt.close(fig)
