"""Check when two front crests can share one spline."""

import numpy as np
import pytest
import xarray as xr

from frontfinder.postprocess.splines import SplineConfig, extract_fronts


@pytest.mark.parametrize(
	("gap", "support", "offset", "count"),
	[
		(8, 0.16, 0, 1),
		(8, 0.0, 0, 2),
		(32, 0.16, 0, 2),
		(2, 0.16, 6, 2),
	],
)
def test_occluded_gap(gap: int, support: float, offset: int, count: int) -> None:
	"""Join aligned ends only where a weaker signal continues across the gap."""
	values = np.full((32, 120), support)
	values[12, 5:45] = 0.8
	values[12 + offset, 45 + gap : 118] = 0.8
	grid = xr.Dataset(
		{"OF": (("latitude", "longitude"), values)},
		coords={"latitude": 70 - np.arange(32) * 0.25, "longitude": np.arange(120) * 0.25},
	)
	fronts = extract_fronts(grid, SplineConfig())
	assert len(fronts) == count
	if count == 1:
		(line,) = fronts[0].lines
		(section,) = line
		assert np.ptp(section.lon) > 24
		assert section.probability.min() == pytest.approx(support)


@pytest.mark.parametrize("crossing", [False, True])
def test_global_gap(crossing: bool) -> None:
	"""Join across the longitude seam unless another crest crosses the gap."""
	values = np.full((40, 720), 0.15)
	values[20, -30:-4] = 0.9
	values[20, 4:30] = 0.9
	if crossing:
		values[5:35, 0] = 0.9
	grid = xr.Dataset(
		{"OF": (("latitude", "longitude"), values)},
		coords={"latitude": 70 - np.arange(40) * 0.5, "longitude": np.arange(720) * 0.5},
	)
	fronts = extract_fronts(grid, SplineConfig())
	assert len(fronts) == (3 if crossing else 1)
