"""PSF reconstruction utilities for PSFZerNet.

This module provides :class:`PSF_Reconstruction`, which wraps a
``psfcraft`` generator to reconstruct PSF images from predicted Zernike
coefficients, and standalone metrics for evaluating reconstruction quality.

.. note::
    ``psfcraft`` must be installed separately. This module will raise an
    ``ImportError`` at import time if it is missing.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from psfcraft import utils as psfcraft_utils  # type: ignore[import-untyped]


class PSF_Reconstruction:
    """Reconstruct PSF images from Zernike coefficients using psfcraft.

    .. note::
        Requires ``psfcraft`` and assumes the :class:`~psfzernet.utils.PSF_Reader`
        was used with the **default** normalization (``min_max`` for PSFs,
        ``max`` for weights).

    Parameters
    ----------
    reader:
        A :class:`~psfzernet.utils.PSF_Reader` instance that has been
        preprocessed (i.e. :meth:`~PSF_Reader.preprocess` was called).
    """

    def __init__(self, reader) -> None:  # noqa: ANN001
        from psfcraft.utils import PSF_Generator as _Generator  # type: ignore[import-untyped]

        self.reader = reader

        gen = _Generator(
            optics_name=reader.optics_name,
            optics_version=reader.optics_version,
            optics_primary_radius=0.5,   # metres
            optics_secondary_radius=0.1,  # metres
            size_psf=reader.size_psf,
            N_psfs=reader.n_psfs,
            wfe_budget=[0.0] * reader.n_orders,
            source=reader.source,
            chromatism="mono",
            filter=None,
            sampling_wl=None,
        )
        gen.optical_system_initiator()
        self.generator = gen

    # ------------------------------------------------------------------
    # Coefficient normalization helpers
    # ------------------------------------------------------------------

    def normalize_coefs(self, coefficients: np.ndarray) -> np.ndarray:
        """Normalize Zernike coefficients to the ``[-1, 1]`` range.

        Divides by the maximum WFE budget (in nm) so that the coefficients
        match the scale expected by the network.

        Parameters
        ----------
        coefficients:
            Raw Zernike coefficients in metres.

        Returns
        -------
        numpy.ndarray
            Normalized coefficients (dimensionless, scaled by WFE budget).
        """
        return coefficients / max(self.reader.wfe_budget) * 1e9

    def denormalize_coefs(self, coefficients: np.ndarray) -> np.ndarray:
        """Convert normalized Zernike coefficients back to metres.

        Inverse of :meth:`normalize_coefs`.

        Parameters
        ----------
        coefficients:
            Normalized Zernike coefficients (network output scale).

        Returns
        -------
        numpy.ndarray
            Coefficients in metres.
        """
        return coefficients * max(self.reader.wfe_budget) * 1e-9

    # ------------------------------------------------------------------
    # PSF normalization helpers
    # ------------------------------------------------------------------

    def _get_stats(self, which: str) -> tuple[float, float, float, float]:
        """Retrieve stored normalization statistics for a data split.

        Parameters
        ----------
        which:
            One of ``'X'``, ``'X_noisy'``, ``'Y'``, ``'Y_abs'``.

        Returns
        -------
        tuple[float, float, float, float]
            ``(min, max, mean, std)`` as stored during preprocessing.

        Raises
        ------
        KeyError
            If *which* is not a valid key.
        """
        valid = {"X", "X_noisy", "Y", "Y_abs"}
        if which not in valid:
            raise KeyError(
                f"'{which}' is not a valid data key. Choose from: {sorted(valid)}."
            )
        stats = self.reader.dict_min_max_mean_std[which]
        return stats["min"], stats["max"], stats["mean"], stats["std"]

    def normalize_psf(self, psf: np.ndarray, which: str = "X") -> np.ndarray:
        """Apply min-max normalization to a PSF using stored statistics.

        Parameters
        ----------
        psf:
            Raw PSF array.
        which:
            Data split key (``'X'`` or ``'X_noisy'``). Defaults to ``'X'``.

        Returns
        -------
        numpy.ndarray
            Normalized PSF in ``[0, 1]``.
        """
        mini, maxi, _, _ = self._get_stats(which)
        return (psf - mini) / (maxi - mini)

    def denormalize_psf(self, psf: np.ndarray, which: str = "X") -> np.ndarray:
        """Reverse min-max normalization of a PSF using stored statistics.

        Parameters
        ----------
        psf:
            Normalized PSF array in ``[0, 1]``.
        which:
            Data split key (``'X'`` or ``'X_noisy'``). Defaults to ``'X'``.

        Returns
        -------
        numpy.ndarray
            PSF in its original intensity scale.
        """
        mini, maxi, _, _ = self._get_stats(which)
        return psf * (maxi - mini) + mini

    # ------------------------------------------------------------------
    # PSF reconstruction
    # ------------------------------------------------------------------

    def reconstruct_psf(
        self,
        coefficients: np.ndarray,
        oversampled: bool = False,
        maximum_index: Optional[int] = None,
    ) -> np.ndarray:
        """Reconstruct a single PSF from normalized Zernike coefficients.

        Parameters
        ----------
        coefficients:
            Normalized Zernike coefficients (network output), shape
            ``(n_orders,)``. Piston is **not** included.
        oversampled:
            If ``True``, return the oversampled PSF; otherwise return the
            detector-sampled PSF. Defaults to ``False``.
        maximum_index:
            Maximum number of Zernike orders to use for reconstruction.
            ``None`` uses all orders in *coefficients*.

        Returns
        -------
        numpy.ndarray
            Reconstructed PSF image of shape ``(H, W)``.
        """
        denorm = self.denormalize_coefs(coefficients)
        if maximum_index is not None:
            denorm = denorm[:maximum_index]
        # Prepend piston (j=1) as zero — it has no observable effect on the PSF.
        denorm = np.insert(denorm, 0, 0.0)
        _, oversampled_psf, sampled_psf = self.generator.simulate_single_psf(
            wfe_budget=denorm,
            source=self.reader.source,
        )
        return oversampled_psf if oversampled else sampled_psf

    def reconstruct_psfs(
        self,
        coefficients: np.ndarray,
        oversampled: bool = False,
        maximum_index: Optional[int] = None,
    ) -> np.ndarray:
        """Reconstruct a batch of PSFs from normalized Zernike coefficients.

        Parameters
        ----------
        coefficients:
            Array of shape ``(n_samples, n_orders)``.
        oversampled:
            If ``True``, return oversampled PSFs. Defaults to ``False``.
        maximum_index:
            Maximum number of Zernike orders to use. ``None`` uses all.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_samples, H, W)``.
        """
        psfs = np.zeros((coefficients.shape[0], self.reader.size_psf, self.reader.size_psf))
        for i in range(coefficients.shape[0]):
            psfs[i] = self.reconstruct_psf(
                coefficients[i],
                oversampled=oversampled,
                maximum_index=maximum_index,
            )
        return psfs


# ---------------------------------------------------------------------------
# Standalone PSF comparison metrics
# ---------------------------------------------------------------------------

def pixel_wise_difference(psf1: np.ndarray, psf2: np.ndarray) -> float:
    """Compute the Frobenius norm of the pixel-wise absolute difference.

    This is the reconstruction error metric from the SPIE 2024 paper
    (equation 9)::

        ε = ‖PSF_true − PSF(α)‖_F

    ``np.linalg.norm`` on a 2-D array defaults to the Frobenius norm,
    which yields a single scalar capturing the total reconstruction error.

    Parameters
    ----------
    psf1, psf2:
        PSF arrays of the same shape.

    Returns
    -------
    float
        ``‖psf1 - psf2‖_F`` (Frobenius norm).
    """
    return float(np.linalg.norm(np.abs(psf1 - psf2)))


def extract_histogram(image: np.ndarray, bins: int = 256) -> np.ndarray:
    """Compute a 1-D intensity histogram of an image.

    Parameters
    ----------
    image:
        2-D image array.
    bins:
        Number of histogram bins. Defaults to ``256``.

    Returns
    -------
    numpy.ndarray
        Histogram counts, shape ``(bins,)``.
    """
    hist, _ = np.histogram(image.ravel(), bins=bins, range=(0, 256))
    return hist


def feature_based_comparison(psf1: np.ndarray, psf2: np.ndarray) -> float:
    """Compare two PSFs via the L2 distance between their histograms.

    Parameters
    ----------
    psf1, psf2:
        PSF arrays of the same shape.

    Returns
    -------
    float
        L2 distance between the intensity histograms of *psf1* and *psf2*.
    """
    return float(np.linalg.norm(extract_histogram(psf1) - extract_histogram(psf2)))


# def plot_psf_reconstruction_errors(error_data):
#     """
#     Plots the statistics of errors between reconstructed PSF images 
#     using predicted Zernike coefficients and the real PSF images.
    
#     Parameters:
#         error_data (ndarray): Array containing error values between 
#                             reconstructed and real PSF images.
#     """
#     from matplotlib import pyplot as plt 
#     from psfzernet.utils import Optical_aberration_names_short, Symmetrical_orders_indexes
#     plt.figure(figsize=(15,5))
#     ax = plt.gca()
    
#     # Plotting median and mean errors
#     median_error = np.median(error_data, axis=0)
#     plt.plot(median_error, color='blue', label='Median Error')
#     plt.fill_between(range(len(error_data[0])), np.percentile(error_data, 25, axis=0),
#                     np.percentile(error_data, 75, axis=0), alpha=0.3, color='orange', label='Interquartile Range')
#     plt.fill_between(range(len(error_data[0])), np.min(error_data, axis=0), np.max(error_data, axis=0), alpha=0.2, color='yellow', label='Min-Max Range')

#     # Adjusting x-axis ticks and labels
#     major_ticks = np.arange(0, len(error_data[0]), 1)
#     ax.set_xticks(major_ticks)
#     ax.set_xticklabels(Optical_aberration_names_short[1:error_data.shape[1]+1], rotation=60)

#     # Highlighting symmetrical orders
#     for i, line in enumerate(ax.get_xgridlines()):
#         if i+1 in Symmetrical_orders_indexes:
#             line.set_color('red')
#             line.set_linewidth(2)
#             line.set_linestyle('--')
    
#     # Setting y-axis to logarithmic scale and adding labels, title, legend, and grid
#     plt.yscale('log')
#     plt.xlabel('Optical Aberrations')
#     plt.ylabel('Error Value')
#     plt.title('Error Between Reconstructed and Real PSF Images')
#     plt.legend()
#     plt.grid(True)
#     plt.show()

def plot_psf_reconstruction_errors(error_data):
    """
    Plots the statistics of errors between reconstructed PSF images 
    using predicted Zernike coefficients and the real PSF images.
    
    Parameters:
        error_data (ndarray): Array containing error values between 
                              reconstructed and real PSF images.
    """
    from matplotlib import pyplot as plt
    from psfzernet.utils import Optical_aberration_names_short, Symmetrical_orders_indexes
    plt.figure(figsize=(18,5))
    ax = plt.gca()
    
    # Plotting median and mean errors
    median_error = np.median(error_data, axis=0)
    plt.plot(median_error, color='blue', label='Median Error')
    plt.fill_between(range(len(error_data[0])), np.percentile(error_data, 25, axis=0),
                     np.percentile(error_data, 75, axis=0), alpha=0.3, color='orange', label='Interquartile Range')
    plt.fill_between(range(len(error_data[0])), np.min(error_data, axis=0), np.max(error_data, axis=0), alpha=0.2, color='yellow', label='Min-Max Range')
    

    # Adjusting x-axis ticks and labels
    major_ticks = np.arange(0, len(error_data[0]), 1)
    ax.set_xticks(major_ticks)
    ax.set_xticklabels(Optical_aberration_names_short[1:error_data.shape[1]+1], rotation=60)
    idx = [Optical_aberration_names_short.index(name)+1 for name in Optical_aberration_names_short[1:error_data.shape[1]+1]]

    # Highlighting symmetrical orders
    for i, line in enumerate(ax.get_xgridlines()):
        if i+1 in Symmetrical_orders_indexes:
            line.set_color('red')
            line.set_linewidth(2)
            line.set_linestyle('--')
    
    # Setting y-axis to logarithmic scale and adding labels, title, legend, and grid
    plt.yscale('log')
    plt.xlabel('Optical aberrations')
    plt.ylabel('Error Value (log scale)')
    # plt.title('Error Between Reconstructed and Real PSF Images')
    plt.legend()
    plt.grid(True)
    ax2 = ax.twiny()
    ax2.set_xticks(major_ticks)
    ax2.set_xticklabels([str(e) if e!=0 else "" for e in idx], rotation=60)
    # ax2.set_xlabel(r"Max Noll index $N_{orders}$") 
    ax2.set_xlabel(r"Max Noll index $j_{max}$") 
    ax.set_xlim(0,19)
    ax2.set_xlim(ax.get_xlim())
    # plt.title('Reconstruction error of PSF for cumulative order consideration')
    plt.title('')
    plt.show()