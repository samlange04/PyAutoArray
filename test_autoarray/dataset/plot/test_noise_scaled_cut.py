"""Dataset plots leave noise-scaled pixels out of the data, noise-map and S/N panels (display only)."""
import numpy as np
import matplotlib.pyplot as plt
import pytest

import autoarray as aa
import autoarray.dataset.plot.imaging_plots as imaging_plots
from autoarray.dataset.plot.imaging_plots import (
    noise_scaled_pixels_from,
    subplot_imaging_dataset,
    subplot_imaging_dataset_intro,
    subplot_imaging_dataset_list,
)


def scaled_dataset():
    rng = np.random.default_rng(1)
    noise = 0.01 + 0.04 * rng.random((9, 9))  # real noise spans 5x
    dataset = aa.Imaging(
        data=aa.Array2D.no_mask(rng.random((9, 9)), pixel_scales=0.1),
        noise_map=aa.Array2D.no_mask(noise, pixel_scales=0.1),
        psf=aa.Convolver(kernel=aa.Array2D.no_mask(np.ones((3, 3)) / 9, pixel_scales=0.1)),
    )
    region = np.ones((9, 9), dtype=bool)  # apply_noise_scaling scales the mask's False pixels
    region[1:3, 5:8] = False
    scale = aa.Mask2D(mask=region, pixel_scales=0.1)
    return dataset.apply_noise_scaling(mask=scale), ~region


@pytest.fixture(name="saved")
def make_saved(monkeypatch):
    """Keep each figure the plot functions would save or show."""
    figures = []
    monkeypatch.setattr(imaging_plots, "subplot_save", lambda fig, *a, **k: figures.append(fig))
    yield figures
    plt.close("all")


def _panel(fig, title):
    return next(ax for ax in fig.axes if ax.images and ax.get_title() == title)


def test__noise_scaled_pixels_are_found_from_the_noise_map():
    dataset, expected = scaled_dataset()
    np.testing.assert_array_equal(noise_scaled_pixels_from(dataset), expected)


def test__no_scaled_pixels_gives_none():
    dataset, _ = scaled_dataset()
    clean = aa.Imaging(
        data=dataset.data,
        noise_map=aa.Array2D.no_mask(np.full((9, 9), 0.02), pixel_scales=0.1),
        psf=dataset.psf,
    )
    assert noise_scaled_pixels_from(clean) is None
    assert noise_scaled_pixels_from(dataset, factor=None) is None


def test__most_of_the_stamp_scaled_still_found():
    dataset, _ = scaled_dataset()
    region = np.ones((9, 9), dtype=bool)
    region[:, :7] = False  # 63 of 81 pixels scaled
    scaled = dataset.apply_noise_scaling(mask=aa.Mask2D(mask=region, pixel_scales=0.1))
    assert noise_scaled_pixels_from(scaled).sum() >= 63


@pytest.mark.parametrize("cut", [True, False])
def test__subplot_noise_panel_scale(cut, saved):
    dataset, expected = scaled_dataset()
    noise_before = dataset.noise_map.native.array.copy()
    data_before = dataset.data.native.array.copy()
    subplot_imaging_dataset(dataset, cut_noise_scaled=cut)
    fig = saved[-1]
    image = _panel(fig, "Noise-Map").images[0]
    vmin, vmax = image.get_clim()
    if cut:
        assert vmax < 0.05 + 1e-9  # the real noise sets the scale
        shown = np.ma.filled(np.ma.asarray(image.get_array(), dtype=float), np.nan)
        assert np.isnan(shown[expected]).all()
        assert np.isfinite(shown[~expected]).all()
    else:
        assert vmax == pytest.approx(1e8)
    np.testing.assert_array_equal(dataset.noise_map.native.array, noise_before)
    np.testing.assert_array_equal(dataset.data.native.array, data_before)


def test__subplot_list_and_intro_cut(saved):
    dataset, _ = scaled_dataset()
    subplot_imaging_dataset_list([dataset, dataset])
    fig = saved[-1]
    noise_panels = [ax for ax in fig.axes if ax.images and ax.get_title() == "Noise Map"]
    assert len(noise_panels) == 2
    assert all(ax.images[0].get_clim()[1] < 0.05 + 1e-9 for ax in noise_panels)

    fig = subplot_imaging_dataset_intro(dataset)
    assert _panel(fig, "Noise map").images[0].get_clim()[1] < 0.05 + 1e-9
