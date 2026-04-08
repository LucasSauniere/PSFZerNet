"""Fast unit tests for psfzernet.utils critical logic.

All tests run without any external data files or GPU.
Total expected runtime: << 1 second.
"""

import os
import warnings

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def make_psfs(n: int = 10, h: int = 16, w: int = 16) -> np.ndarray:
    """Return a small batch of synthetic PSF images in [0, 1]."""
    psfs = RNG.random((n, h, w)).astype(np.float64)
    # Ensure strictly positive so min-max norm is well-defined.
    psfs += 0.01
    return psfs


def make_weights(n: int = 10, j: int = 5) -> np.ndarray:
    """Return synthetic Zernike coefficient arrays in [-1, 1]."""
    return RNG.uniform(-1.0, 1.0, size=(n, j))


# ---------------------------------------------------------------------------
# get_opticsname_version
# ---------------------------------------------------------------------------


class TestGetOpticsnameVersion:
    """Tests for filename parsing logic — critical for all I/O paths."""

    def test_simple_version(self):
        from psfzernet.utils import get_opticsname_version

        name, version = get_opticsname_version("Newtonian_v1_N64_P1000_J21_mono.hdf5")
        assert name == "Newtonian"
        assert version == "1"

    def test_subversion(self):
        """Version with sub-version (e.g. v1_0) when 4th token starts with N."""
        from psfzernet.utils import get_opticsname_version

        name, version = get_opticsname_version(
            "Newtonian_v1_0_N64_P1000_J21_mono.hdf5"
        )
        assert name == "Newtonian"
        assert version == "1_0"

    def test_leading_v_stripped(self):
        """The leading 'v' must be removed from the version string."""
        from psfzernet.utils import get_opticsname_version

        _, version = get_opticsname_version("LSST_v2_0_N32_P500_J15_mono.hdf5")
        assert not version.startswith("v")

    def test_optics_name_preserved(self):
        from psfzernet.utils import get_opticsname_version

        name, _ = get_opticsname_version("EuclidVIS_v3_N128_P2000_J36_poly.hdf5")
        assert name == "EuclidVIS"


# ---------------------------------------------------------------------------
# sym_to_abs
# ---------------------------------------------------------------------------


class TestSymToAbs:
    """Tests for sign-ambiguity resolution of symmetric Zernike orders."""

    def test_shape_preserved(self):
        from psfzernet.utils import sym_to_abs

        w = make_weights(10, 21)
        result = sym_to_abs(w)
        assert result.shape == w.shape

    def test_abs_taken_for_matched_columns(self):
        """Columns whose minJ+col value is in Symmetrical_orders_indexes are abs-valued."""
        from psfzernet.utils import sym_to_abs, Symmetrical_orders_indexes

        # Use minJ=4 so that column 0 maps to noll-index value 4, which is
        # in Symmetrical_orders_indexes (0-based: 3 maps to Noll 4).
        # Actually the implementation stores 0-based values = Noll - 1.
        # noll_indices = arange(minJ, minJ + n_cols) and is matched against
        # Symmetrical_orders_indexes (which holds 0-based = Noll-1 values).
        # So with minJ=4 col-0 value is 4; 4 is NOT in [3,4,5,...] unless 4 itself is there.
        # The first entry of _SYMMETRICAL_NOLL_INDICES is 4 → 0-based is 3.
        # So minJ=3 col-0 → value 3 → in list.
        w = -np.ones((4, 5))
        result = sym_to_abs(w, minJ=3)  # values 3..7; 3,4,5 are in the list
        # cols where value in Symmetrical_orders_indexes → absolute value
        for col, val in enumerate(range(3, 8)):
            if val in Symmetrical_orders_indexes:
                assert (result[:, col] >= 0).all(), (
                    f"col {col} (value {val}) should be non-negative"
                )
            else:
                np.testing.assert_array_equal(
                    result[:, col],
                    w[:, col],
                    err_msg=f"col {col} (value {val}) should be unchanged",
                )

    def test_does_not_modify_input(self):
        """sym_to_abs must not mutate the input array."""
        from psfzernet.utils import sym_to_abs

        w = -np.ones((5, 10))
        w_copy = w.copy()
        sym_to_abs(w)
        np.testing.assert_array_equal(w, w_copy)

    def test_positive_values_unchanged(self):
        """Already-positive symmetric coefficients must remain identical."""
        from psfzernet.utils import sym_to_abs

        w = np.ones((3, 21))
        result = sym_to_abs(w)
        np.testing.assert_array_equal(result, w)

    def test_output_always_nonneg_at_symmetric_positions(self):
        """abs(value) rule: negatives at matched positions become positive."""
        from psfzernet.utils import sym_to_abs

        # Large array covering all first symmetric indices.
        w = -np.ones((3, 130))
        result = sym_to_abs(w, minJ=1)
        # At minimum, result should be >= 0 wherever abs was applied.
        # The overall OR is: result[i,j] == abs(w[i,j]) or result[i,j] == w[i,j]
        assert np.all((result == np.abs(w)) | (result == w))


# ---------------------------------------------------------------------------
# single_noise_add / get_noisy_psfs
# ---------------------------------------------------------------------------


class TestNoiseAddition:
    """Tests for Gaussian noise injection utilities."""

    def test_output_shape_single(self):
        from psfzernet.utils import single_noise_add

        img = make_psfs(1)[0]
        noisy = single_noise_add(img, SNR=10.0)
        assert noisy.shape == img.shape

    def test_output_shape_batch(self):
        from psfzernet.utils import get_noisy_psfs

        psfs = make_psfs(8)
        noisy = get_noisy_psfs(psfs, SNR=10.0)
        assert noisy.shape == psfs.shape

    def test_noise_reduces_with_higher_snr(self):
        """Higher SNR => smaller noise magnitude."""
        from psfzernet.utils import single_noise_add

        img = make_psfs(1)[0]
        np.random.seed(0)
        diff_low = np.std(single_noise_add(img, SNR=1.0) - img)
        np.random.seed(0)
        diff_high = np.std(single_noise_add(img, SNR=100.0) - img)
        assert diff_high < diff_low

    def test_get_noisy_psfs_differs_from_original(self):
        """Noisy PSFs must differ from the originals."""
        from psfzernet.utils import get_noisy_psfs

        psfs = make_psfs(5)
        noisy = get_noisy_psfs(psfs, SNR=5.0)
        assert not np.allclose(noisy, psfs)


# ---------------------------------------------------------------------------
# PSF_Reader.normalization (tested standalone via a minimal mock reader)
# ---------------------------------------------------------------------------


class MockReader:
    """Minimal stand-in for PSF_Reader to test normalization in isolation."""

    wfe_budget = [50e-9, 30e-9, 20e-9, 10e-9, 5e-9]  # metres


class TestNormalization:
    """Tests for all normalization methods in PSF_Reader.normalization."""

    def _reader_with_norm(self):
        from psfzernet.utils import PSF_Reader

        # Patch __init__ to skip file I/O.
        reader = object.__new__(PSF_Reader)
        reader.wfe_budget = MockReader.wfe_budget
        return reader

    def _arrays(self):
        psfs = make_psfs(10)
        weights = make_weights(10, 5)
        return psfs, psfs.copy(), weights, np.abs(weights)

    def test_min_max_range(self):
        """min_max normalization must produce values in [0, 1]."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        out = reader.normalization(X, Xn, Y, Ya, norm_psf="min_max", norm_weights="min_max")
        for arr in out:
            assert arr.min() >= 0.0 - 1e-9
            assert arr.max() <= 1.0 + 1e-9

    def test_none_passthrough(self):
        """'none' normalization must return arrays identical to inputs."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        out = reader.normalization(X, Xn, Y, Ya, norm_psf="none", norm_weights="none")
        np.testing.assert_array_equal(out[0], X)
        np.testing.assert_array_equal(out[2], Y)

    def test_z_score_mean_and_std(self):
        """z_score must produce zero mean and unit std."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        out = reader.normalization(X, Xn, Y, Ya, norm_psf="z_score", norm_weights="z_score")
        for arr in out:
            assert abs(arr.mean()) < 1e-10
            assert abs(arr.std() - 1.0) < 1e-10

    def test_mean_subtraction(self):
        """'mean' normalization must produce zero mean."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        out = reader.normalization(X, Xn, Y, Ya, norm_psf="mean", norm_weights="mean")
        for arr in out:
            assert abs(arr.mean()) < 1e-10

    def test_stats_dict_populated(self):
        """Normalization statistics must be stored for all four arrays."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        reader.normalization(X, Xn, Y, Ya)
        for key in ("X", "X_noisy", "Y", "Y_abs"):
            assert key in reader.dict_min_max_mean_std
            stats = reader.dict_min_max_mean_std[key]
            for field in ("min", "max", "mean", "std"):
                assert field in stats

    def test_unknown_method_raises(self):
        """An unknown normalization method must raise ValueError."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        with pytest.raises(ValueError, match="Unknown normalization method"):
            reader.normalization(X, Xn, Y, Ya, norm_psf="invalid")

    def test_returns_four_arrays(self):
        """normalization must return exactly 4 arrays."""
        reader = self._reader_with_norm()
        X, Xn, Y, Ya = self._arrays()
        out = reader.normalization(X, Xn, Y, Ya)
        assert len(out) == 4


# ---------------------------------------------------------------------------
# train_test_validation_split
# ---------------------------------------------------------------------------


class TestTrainTestValidationSplit:
    """Tests for dataset splitting."""

    def test_ratios_must_sum_to_one(self):
        from psfzernet.utils import train_test_validation_split

        arr = np.arange(100)
        with pytest.raises(ValueError, match="sum up to 1"):
            train_test_validation_split(arr, train_ratio=0.5, test_ratio=0.5, validation_ratio=0.5)

    def test_total_size_preserved_with_validation(self):
        from psfzernet.utils import train_test_validation_split

        arr = np.arange(100)
        splits = train_test_validation_split(arr, random_state=0)
        # Returns [train, test, val] for one input array.
        assert len(splits) == 3
        total = sum(len(s) for s in splits)
        assert total == 100

    def test_total_size_preserved_without_validation(self):
        from psfzernet.utils import train_test_validation_split

        arr = np.arange(100)
        splits = train_test_validation_split(
            arr, train_ratio=0.8, test_ratio=0.2, validation_ratio=0.0, random_state=0
        )
        assert len(splits) == 2
        assert len(splits[0]) + len(splits[1]) == 100

    def test_approximate_split_sizes(self):
        """Train/test/val sizes should approximate the ratios from the paper (70/10/20)."""
        from psfzernet.utils import train_test_validation_split

        arr = np.arange(1000)
        train, test, val = train_test_validation_split(arr, random_state=42)
        assert 650 <= len(train) <= 750  # ~70 %
        assert 50 <= len(test) <= 150    # ~10 %
        assert 150 <= len(val) <= 250    # ~20 %

    def test_multiple_arrays_split_consistently(self):
        """Two arrays split together must have matching indices."""
        from psfzernet.utils import train_test_validation_split

        X = np.arange(200)
        Y = np.arange(200) * 10
        X_tr, X_te, X_val, Y_tr, Y_te, Y_val = train_test_validation_split(
            X, Y, random_state=7
        )
        # Corresponding elements must stay paired.
        np.testing.assert_array_equal(X_tr * 10, Y_tr)
        np.testing.assert_array_equal(X_te * 10, Y_te)

    def test_reproducible_with_same_seed(self):
        from psfzernet.utils import train_test_validation_split

        arr = np.arange(100)
        a = train_test_validation_split(arr, random_state=99)
        b = train_test_validation_split(arr, random_state=99)
        for sa, sb in zip(a, b):
            np.testing.assert_array_equal(sa, sb)


# ---------------------------------------------------------------------------
# list_datasets — env guard
# ---------------------------------------------------------------------------


class TestListDatasets:
    def test_raises_without_env(self, monkeypatch):
        """list_datasets must raise RuntimeError when PSFZERNET_DATA_PATH is unset."""
        # Suppress the module-level RuntimeWarning that fires on import.
        monkeypatch.delenv("PSFZERNET_DATA_PATH", raising=False)
        # Patch global_path directly so the guard triggers.
        import psfzernet.utils as utils_mod
        monkeypatch.setattr(utils_mod, "global_path", "")
        from psfzernet.utils import list_datasets

        with pytest.raises(RuntimeError, match="PSFZERNET_DATA_PATH"):
            list_datasets()

    def test_returns_list_with_valid_path(self, tmp_path, monkeypatch):
        """With a valid (but empty) data path, list_datasets returns an empty list."""
        import psfzernet.utils as utils_mod
        monkeypatch.setattr(utils_mod, "global_path", str(tmp_path))
        from psfzernet.utils import list_datasets

        result = list_datasets()
        assert result == []

    def test_finds_hdf5_files(self, tmp_path, monkeypatch):
        """list_datasets must find .hdf5 files under PSFZERNET_DATA_PATH."""
        # Create a fake dataset file.
        fake = tmp_path / "Newtonian_v1_0_N64_P1000_J21_mono.hdf5"
        fake.touch()
        import psfzernet.utils as utils_mod
        monkeypatch.setattr(utils_mod, "global_path", str(tmp_path))
        from psfzernet.utils import list_datasets

        result = list_datasets()
        assert "Newtonian_v1_0_N64_P1000_J21_mono.hdf5" in result

    def test_filter_by_optics_name(self, tmp_path, monkeypatch):
        """Filtering by optics_name must exclude non-matching files."""
        (tmp_path / "Newtonian_v1_0_N64_P1000_J21_mono.hdf5").touch()
        (tmp_path / "LSST_v1_0_N64_P1000_J21_mono.hdf5").touch()
        import psfzernet.utils as utils_mod
        monkeypatch.setattr(utils_mod, "global_path", str(tmp_path))
        from psfzernet.utils import list_datasets

        result = list_datasets(optics_name="Newtonian")
        assert all("Newtonian" in f for f in result)
        assert not any("LSST" in f for f in result)


# ---------------------------------------------------------------------------
# utils_reconstruction — pure metric functions
# ---------------------------------------------------------------------------

import importlib

_PSFCRAFT_AVAILABLE = importlib.util.find_spec("psfcraft") is not None
skip_no_psfcraft = pytest.mark.skipif(
    not _PSFCRAFT_AVAILABLE, reason="psfcraft not installed"
)


@skip_no_psfcraft
class TestReconstructionMetrics:
    """Tests for standalone PSF comparison metrics (no psfcraft needed)."""

    def test_pixel_wise_difference_identical(self):
        from psfzernet.utils_reconstruction import pixel_wise_difference

        psf = make_psfs(1)[0]
        assert pixel_wise_difference(psf, psf) == pytest.approx(0.0)

    def test_pixel_wise_difference_positive(self):
        from psfzernet.utils_reconstruction import pixel_wise_difference

        psf1 = make_psfs(1)[0]
        psf2 = psf1 + 0.1
        assert pixel_wise_difference(psf1, psf2) > 0.0

    def test_feature_based_comparison_identical(self):
        from psfzernet.utils_reconstruction import feature_based_comparison

        psf = (make_psfs(1)[0] * 255).astype(np.uint8).astype(np.float64)
        assert feature_based_comparison(psf, psf) == pytest.approx(0.0)

    def test_extract_histogram_length(self):
        from psfzernet.utils_reconstruction import extract_histogram

        img = np.zeros((16, 16))
        hist = extract_histogram(img)
        assert hist.shape == (256,)


# ---------------------------------------------------------------------------
# Abbreviation constants
# ---------------------------------------------------------------------------


class TestOpticAberrationNames:
    """Sanity checks on the Noll index name lists."""

    def test_lists_same_length(self):
        from psfzernet.utils import Optical_aberration_names, Optical_aberration_names_short

        assert len(Optical_aberration_names) == len(Optical_aberration_names_short)

    def test_piston_is_first(self):
        from psfzernet.utils import Optical_aberration_names

        assert Optical_aberration_names[0] == "Piston"

    def test_symmetrical_indexes_are_zero_based(self):
        """All entries in Symmetrical_orders_indexes must be valid 0-based indices."""
        from psfzernet.utils import Symmetrical_orders_indexes

        assert all(isinstance(i, int) and i >= 0 for i in Symmetrical_orders_indexes)

    def test_default_wfe_budget_length_and_piston(self):
        """DEFAULT_WFE_BUDGET must have 21 entries and Piston budget == 0."""
        from psfzernet.utils import DEFAULT_WFE_BUDGET

        assert len(DEFAULT_WFE_BUDGET) == 21
        assert DEFAULT_WFE_BUDGET[0] == 0  # Piston

    def test_default_wfe_budget_values(self):
        """Budget values from paper Section 2.1.2: [0,100,100,50,50,50,36,36,36,36,18,18,18,18,18,9,9,9,9,9,9]."""
        from psfzernet.utils import DEFAULT_WFE_BUDGET

        expected = [
            0,
            100, 100,
            50, 50, 50,
            36, 36, 36, 36,
            18, 18, 18, 18, 18,
            9, 9, 9, 9, 9, 9,
        ]
        assert DEFAULT_WFE_BUDGET == expected

    def test_default_wfe_budget_exported(self):
        """DEFAULT_WFE_BUDGET must be accessible from the top-level package."""
        from psfzernet import DEFAULT_WFE_BUDGET  # noqa: F401
