"""Core utilities for PSFZerNet.

This module provides:
- Dataset and model path helpers
- PSF dataset reading and preprocessing (``PSF_Reader``)
- Keras-based model management (``PSF_ZerNet``)
- Data splitting, noise injection, and visualization utilities

The environment variable ``PSFZERNET_DATA_PATH`` must be set to the root
directory where PSFCraft datasets and PSFZerNet models are stored.
"""

from __future__ import annotations

import os
from math import ceil
from typing import Optional

import h5py
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

try:
    from tensorflow import keras  # type: ignore[import-untyped]
except ImportError:
    keras = None  # type: ignore[assignment]


# Root directory for datasets and models, resolved from the environment.
global_path: str = os.environ.get("PSFZERNET_DATA_PATH", "")
if not global_path:
    import warnings
    warnings.warn(
        "PSFZERNET_DATA_PATH is not set. "
        "Dataset and model paths will be unavailable. "
        "Set the environment variable before loading data.",
        RuntimeWarning,
        stacklevel=1,
    )


def get_path_data(optics_name: str, optics_version: str) -> str:
    """Return the directory path for a PSFCraft dataset.

    Parameters
    ----------
    optics_name:
        Name of the optical system (e.g. ``"Newtonian"``).
    optics_version:
        Version string of the dataset (e.g. ``"1_0"``).

    Returns
    -------
    str
        Absolute path to the dataset directory.
    """
    return os.path.join(global_path, "PSFCraft", optics_name, "v" + optics_version)


def get_path_model(optics_name: str, optics_version: str) -> str:
    """Return the directory path for saved PSFZerNet models.

    Parameters
    ----------
    optics_name:
        Name of the optical system.
    optics_version:
        Version string of the model.

    Returns
    -------
    str
        Absolute path to the model directory.
    """
    return os.path.join(global_path, "PSFZerNet", optics_name, "v" + optics_version)

def get_opticsname_version(dataset_name: str) -> tuple[str, str]:
    """Extract the optics name and version from a dataset filename.

    Dataset filenames follow the convention::

        <optics>_v<major>[_<minor>][_N<size>]_P<n>_J<j>_<chromatism>.hdf5

    Parameters
    ----------
    dataset_name:
        Filename of the dataset (e.g.
        ``"Newtonian_v1_0_N64_P10000_J21_mono.hdf5"``).

    Returns
    -------
    tuple[str, str]
        ``(optics_name, optics_version)`` where the leading ``'v'`` is
        stripped from the version string.
    """
    parts = dataset_name.split("_")
    optics_name = parts[0]
    # The version field may include a sub-version (e.g. "v1_0") when the
    # 4th token starts with 'N' (PSF size marker).
    has_subversion = "N" in parts[3]
    optics_version = parts[1] + "_" + parts[2] if has_subversion else parts[1]
    return optics_name, optics_version[1:]  # strip leading 'v'

def list_datasets(
    optics_name: str = "",
    optics_version: str = "",
    psf_size: str = "",
    num_psfs: str = "",
    N_orders: str = "",
    chromatism: str = "",
) -> list[str]:
    """List HDF5 dataset files matching the given filter parameters.

    All parameters are optional. Omitting a parameter (or passing ``""``) means
    that field is not filtered. If no parameters are given, every ``.hdf5``
    file found under ``PSFZERNET_DATA_PATH`` is returned.

    Parameters
    ----------
    optics_name:
        Optical system name prefix (e.g. ``"Newtonian"``).
    optics_version:
        Dataset version string (e.g. ``"1_0"``).
    psf_size:
        PSF image size token (e.g. ``"64"``).
    num_psfs:
        Number of PSFs token (e.g. ``"10000"``).
    N_orders:
        Number of Zernike orders token (e.g. ``"21"``).
    chromatism:
        Chromatism type token (e.g. ``"mono"`` or ``"poly"``).

    Returns
    -------
    list[str]
        Sorted list of matching filenames (basenames only). Empty list if
        none are found.

    Raises
    ------
    RuntimeError
        If ``PSFZERNET_DATA_PATH`` is not set.
    """
    if not global_path:
        raise RuntimeError(
            "PSFZERNET_DATA_PATH is not set. "
            "Cannot search for datasets without a data root."
        )

    prefixes = ["", "_v", "_N", "_P", "_J", "_Ch"]
    params = [optics_name, optics_version, psf_size, num_psfs, N_orders, chromatism]

    def _matches(filename: str) -> bool:
        """Return True if *filename* satisfies all active filters."""
        if not any(params):  # all empty → match everything
            return True
        return all(
            (prefix + param) in filename
            for prefix, param in zip(prefixes, params)
            if param
        )

    hdf5_files: list[str] = [
        f
        for _, _, files in os.walk(global_path)
        for f in files
        if f.endswith(".hdf5") and _matches(f)
    ]
    return sorted(hdf5_files)


def list_models(dataset_name: str) -> list[str]:
    """Return saved model filenames associated with a dataset.

    Parameters
    ----------
    dataset_name:
        Filename of the HDF5 dataset (e.g.
        ``"Newtonian_v1_0_N64_P10000_J21_mono.hdf5"``).

    Returns
    -------
    list[str]
        Sorted list of ``.h5`` model filenames whose name contains the
        dataset stem. Empty list if none are found.
    """
    optics_name, optics_version = get_opticsname_version(dataset_name)
    path = get_path_model(optics_name, optics_version)
    stem = dataset_name.replace(".hdf5", "")
    model_filenames = [
        f
        for _, _, files in os.walk(path)
        for f in files
        if f.endswith(".h5") and stem in f
    ]
    return sorted(model_filenames)


# ---------------------------------------------------------------------------
# Optical aberration names and Noll index helpers
# ---------------------------------------------------------------------------

# Optical aberration names following the Noll indexation scheme.
# The list starts at Noll index j=1 (Piston) and is padded with empty strings
# to cover at least 50 terms. Indices beyond the named list return "".
Optical_aberration_names: list[str] = [name.title() for name in [
    'piston', 'tip', 'tilt', 'defocus', 'oblique astigmatism', 'vertical astigmatism', 'vertical coma', 'horizontal coma',
    'vertical trefoil', 'oblique trefoil', 'primary spherical', 'vertical secondary astigmatism', 'oblique secondary astigmatism',
    'vertical quadrafoil', 'oblique quadrafoil',
    'horizontal secondary coma', 'vertical secondary coma', 'horizontal secondary trefoil', 'vertical secondary trefoil',
    'horizontal pentafoil', 'vertical pentafoil',
]] + 30 * [""]

# Abbreviation map used to shorten long aberration names for plot labels.
Aberrations_abbreviations: list[tuple[str, str]] = [
    ('Vertical', 'V.'), ('Horizontal', 'H.'), ('Oblique', 'Ob.'),
    ('Primary', '1st'), ('Secondary', '2nd'), ('Tertiary', '3rd'), ('Quaternary', '4th'),
    ('Astigmatism', 'Astig.'), ('Coma', 'Coma'),
    ('Trefoil', 'Trefoil'), ('Spherical', 'Sph.'), ('Quadrafoil', 'Quadrafoil'),
]

Optical_aberration_names_short: list[str] = list(Optical_aberration_names)
for _old, _new in Aberrations_abbreviations:
    Optical_aberration_names_short = [s.replace(_old, _new) for s in Optical_aberration_names_short]

# Noll indices (1-based) of Zernike modes that are radially symmetric and
# therefore exhibit a sign ambiguity in the PSF (|a_j| = |-a_j| in intensity).
# Stored as 0-based indices for direct numpy array indexing.
_SYMMETRICAL_NOLL_INDICES = [
    4, 5, 6, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
    57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
    107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
]
Symmetrical_orders_indexes: list[int] = [i - 1 for i in _SYMMETRICAL_NOLL_INDICES]

# WFE budget from the SPIE 2024 paper (Section 2.1.2), in nanometres.
# Index j corresponds to Noll index j (j=1 Piston, always 0).
# Amplitudes decrease with radial order; modes within the same radial order
# share the same budget (Bs = [0, 100, 50, 36, 18, 9] nm per radial order).
DEFAULT_WFE_BUDGET: list[float] = [
    0,                   # j=1  Piston
    100, 100,            # j=2,3  Tip, Tilt  (n=1)
    50, 50, 50,          # j=4-6  Defocus, Astigmatisms  (n=2)
    36, 36, 36, 36,      # j=7-10 Coma, Trefoil  (n=3)
    18, 18, 18, 18, 18,  # j=11-15 Spherical, 2nd Astig, Quadrafoil  (n=4)
    9, 9, 9, 9, 9, 9,    # j=16-21 2nd Coma, 2nd Trefoil, Pentafoil  (n=5)
]  # 21 entries, values in nanometres


def sym_to_abs(weights: np.ndarray, minJ: int = 1) -> np.ndarray:
    """Force ambiguous Zernike coefficients to be non-negative.

    Certain Zernike orders (those with purely radial symmetry, listed in
    ``Symmetrical_orders_indexes``) suffer from a sign ambiguity: the PSF
    is identical for a coefficient and its negative. This function resolves
    the ambiguity by taking the absolute value of those coefficients.

    Parameters
    ----------
    weights:
        Array of shape ``(n_samples, n_orders)`` containing Zernike
        coefficients.
    minJ:
        Noll index of the first column in *weights*. Defaults to ``1``
        (piston already removed → ``2``).

    Returns
    -------
    numpy.ndarray
        Copy of *weights* with symmetric-order coefficients made positive.
    """
    noll_indices = np.arange(minJ, minJ + weights.shape[1])
    symmetric_mask = np.isin(noll_indices, Symmetrical_orders_indexes)
    return np.where(symmetric_mask, np.abs(weights), weights)


############################### MAIN HANDLERS ###############################

    
def single_noise_add(img: np.ndarray, SNR: float) -> np.ndarray:
    """Add Gaussian noise to a single image at a target SNR.

    The noise standard deviation is chosen so that
    ``SNR = ‖signal‖₂ / σ_noise``.

    Parameters
    ----------
    img:
        2-D PSF image array.
    SNR:
        Target signal-to-noise ratio (linear, not dB).

    Returns
    -------
    numpy.ndarray
        Noisy image with the same shape as *img*.
    """
    signal_power = np.sqrt(np.sum(img**2))
    noise_power = signal_power / SNR
    noise = np.random.normal(scale=noise_power, size=img.shape)
    return img + noise


def get_noisy_psfs(psfs: np.ndarray, SNR: float) -> np.ndarray:
    """Add independent Gaussian noise to every PSF in a batch.

    Parameters
    ----------
    psfs:
        Array of shape ``(n_samples, H, W)``.
    SNR:
        Target signal-to-noise ratio (linear, not dB).

    Returns
    -------
    numpy.ndarray
        Noisy PSF array with the same shape as *psfs*.
    """
    return np.stack([single_noise_add(psfs[i], SNR) for i in range(psfs.shape[0])])


class PSF_Reader: 
    """
    Class for reading PSFs from a file.

    Attributes
    ----------
    filename_psfs : str
        Name of the file containing PSFs.
    oversampled : bool
        Whether the PSFs are oversampled.
    scale : float
        Scale factor for the PSFs.
    """
    def __init__(self, filename_psfs, oversampled = False, scale=1):
        """
        Initializes a PSF_Reader object.

        Parameters
        ----------
        filename_psfs : str
            Name of the file containing PSFs.
        oversampled : bool, optional
            Whether the PSFs are oversampled. Defaults to False.
        scale : float, optional
            Scale factor for the PSFs. Defaults to 1.
        """
        self.filename_psfs = filename_psfs
        self.optics_name, self.optics_version = get_opticsname_version(filename_psfs)
        self.filepath = os.path.join(get_path_data(self.optics_name, self.optics_version), filename_psfs)

        self.oversampled = oversampled
        self.scale = scale

        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")

        self.load_metadata()
        # Previous self.load_metadata puts some mess in optics_name and optics_version, so resave it.
        self.optics_name, self.optics_version = get_opticsname_version(filename_psfs)

    def load_metadata(self):
        """
        Loads metadata from the file.
        """
        self.min_J = 1
        with h5py.File(self.filepath, 'r') as file:
            metadata_group = file['METADATA']
            for key in metadata_group.keys():
                setattr(self, key, metadata_group[key][()])
            if self.chromatism == 'poly':
                self.sampling_wl = metadata_group['sampling_wl'][()]
            else:
                self.source = metadata_group['wavelength'][()]

    def get_psfs_weights(self):
        """
        Retrieves PSFs and weights from the file.

        Returns
        -------
        tuple
            Tuple containing PSFs and weights.
        """
        print('Retrieving the psfs and weights.')
        file = h5py.File(self.filepath, 'r')
        step = int(1/self.scale) # To extract only a part of the database respecting the scale.
        if self.oversampled : 
            psfs_dataset,weights_dataset = file['DATA']['all_psfs_oversamp'][()],file['DATA']['all_weights'][()]
        else : 
            psfs_dataset,weights_dataset = file['DATA']['all_psfs'][()],file['DATA']['all_weights'][()]
        psfs = psfs_dataset[::step]
        weights = weights_dataset[::step]

        if file.__bool__():
            file.close()
        return psfs,weights

    def normalization(
        self,
        X: np.ndarray,
        X_noisy: np.ndarray,
        Y: np.ndarray,
        Y_abs: np.ndarray,
        norm_psf: str = "min_max",
        norm_weights: str = "max",
    ) -> list[np.ndarray]:
        """Normalize PSFs and Zernike coefficient arrays.

        Supported methods:

        - ``'none'``: no normalization
        - ``'max'``: divide by global maximum (PSFs) or WFE budget (weights)
        - ``'min_max'``: rescale to ``[0, 1]``
        - ``'mean'``: subtract mean
        - ``'z_score'``: standardize to zero mean and unit variance

        Statistics are stored in ``self.dict_min_max_mean_std`` for later
        denormalization.

        Parameters
        ----------
        X:
            Original PSF array of shape ``(n_samples, H, W)``.
        X_noisy:
            Noisy PSF array of the same shape as *X*.
        Y:
            Zernike coefficient array of shape ``(n_samples, n_orders)``.
        Y_abs:
            Absolute Zernike coefficient array (same shape as *Y*).
        norm_psf:
            Normalization method applied to PSF arrays. Defaults to
            ``'min_max'``.
        norm_weights:
            Normalization method applied to weight arrays. Defaults to
            ``'max'``.

        Returns
        -------
        list[numpy.ndarray]
            ``[X_norm, X_noisy_norm, Y_norm, Y_abs_norm]``.
        """
        self.norm_psf = norm_psf
        self.norm_weights = norm_weights
        self.dict_min_max_mean_std: dict[str, dict[str, float]] = {}
        output: list[np.ndarray] = []

        types = [norm_psf, norm_psf, norm_weights, norm_weights]
        arrays = [X, X_noisy, Y, Y_abs]
        labels = ["X", "X_noisy", "Y", "Y_abs"]

        for count, norm_type, data, label in zip(range(4), types, arrays, labels):
            if norm_type == "none":
                normalized = data
            elif norm_type == "max":
                normalized = (
                    data / data.max()
                    if count == 0
                    else data * 1e9 / max(self.wfe_budget)
                )
            elif norm_type == "min_max":
                normalized = (data - data.min()) / (data.max() - data.min())
            elif norm_type == "mean":
                normalized = data - data.mean()
            elif norm_type == "z_score":
                normalized = (data - data.mean()) / data.std()
            else:
                raise ValueError(
                    f"Unknown normalization method: '{norm_type}'. "
                    "Choose from: 'none', 'max', 'min_max', 'mean', 'z_score'."
                )
            self.dict_min_max_mean_std[label] = {
                "min": float(data.min()),
                "max": float(data.max()),
                "mean": float(data.mean()),
                "std": float(data.std()),
            }
            output.append(normalized)

        return output
    
    def preprocess(self,noise=None):
        """
        Preprocesses the data by resizing the images and normalizing them.

        Parameters
        ----------
        noise : int, optional
            SNR value for the noisy data.

        Returns
        -------
        tuple
            Tuple containing preprocessed PSFs and weights.
        """
        print("\n\nBeginning preprocessing...")
        psfs, weights = self.get_psfs_weights()
        weights = weights[:, 1:]  # We remove the first column which is the piston

        if noise is not None:
            print(f"Adding noise with SNR = {noise} dB to the PSFs.")
            psfs_noisy = self.noisy_data(psfs, SNR=noise)
        else:
            psfs_noisy = np.zeros(psfs.shape)

        # Convert to absolute values the coefficients of Zernike Polynomials with ambiguous orders
        weights_abs = sym_to_abs(weights)

        X_N, X_noisy_N, Y_N, Y_abs_N = self.normalization(psfs, psfs_noisy, weights, weights_abs,
                                                           norm_psf='min_max', norm_weights='max')

        print('Preprocessing done !')
        return X_N, X_noisy_N, Y_N, Y_abs_N


    def noisy_data(self, X, SNR=5):
        """
        Adds random noise to the PSFs.

        Parameters
        ----------
        X : numpy.ndarray
            Array containing the PSFs.
        SNR : float, optional
            Signal-to-Noise Ratio (SNR) for the noisy PSFs. Defaults to 5.

        Returns
        -------
        numpy.ndarray
            Array containing the noisy PSFs.
        """
        X_noisy = get_noisy_psfs(X,SNR)
        return X_noisy
    
    def get_psf(self, index):
        """
        Returns the PSF at the given index.

        Parameters
        ----------
        index : int
            Index of the PSF.

        Returns
        -------
        numpy.ndarray
            PSF at the given index.
        """
        return self.all_psfs[index]

    def get_weight(self, index):
        """
        Returns the weight at the given index.

        Parameters
        ----------
        index : int
            Index of the weight.

        Returns
        -------
        numpy.ndarray
            Weight at the given index.
        """
        return self.all_weights[index]

class PSF_ZerNet:
    """
    prefix is optional and add something to the beginning of the saved model name.
    """
    def __init__(self,reader,show_saved_models=True):
        self.reader = reader   

        if reader.oversampled :
            self.filename_psfs = reader.filename_psfs.replace('N'+str(reader.size_psf),'N'+str(reader.size_psf*4))
        else : 
            self.filename_psfs = reader.filename_psfs
        self.path_model = get_path_model(reader.optics_name, reader.optics_version)

        if show_saved_models:
            for trained_model in self.list_trained_models():
                print(trained_model)
    
    def list_trained_models(self):
        return list_models(dataset_name=self.filename_psfs)
    
    def save_model(self,model=None,prefix=''):
        print('Model path : ',self.path_model)
        try : 
            self.model_name = model.name
        except:
            print('Name not found from built-in model.')
            self.model_name = input("Enter model name : ")
        print('Model name : ',self.model_name)

        self.filename_model = self.model_name+'_'+prefix+'_'+\
                                                    'S'+str(self.reader.scale) +\
                self.filename_psfs.replace('.hdf5','')+'.h5'
        self.filename_model = self.filename_model.replace('__','_')
        self.filename_model = self.filename_model.replace('S1','') 
        # print(self.filename_model)
        self.full_path_model = os.path.join(self.path_model,self.filename_model)

        # Check if the subfolder exists, if not, create it
        subfolder_path = self.path_model
        if not os.path.exists(subfolder_path):
            os.makedirs(subfolder_path)
            print(f"Subfolder '{subfolder_path}' created.\n")

        if self.filename_model in self.list_trained_models():
            print("There is already a model saved with that name.")
            remove = input("Replace trained model ? (y/n)")
            if remove == "y":
                os.remove(os.path.join(self.path_model,self.filename_model))
                print("Existing trained model removed")
                model.save(self.full_path_model)
                print('New trained model successfully saved.')
                return self.full_path_model
            else:
                print("Existing trained model not removed.")
                return None
        else:
            model.save(self.full_path_model)
            print('New trained model successfully saved.')
            return self.full_path_model
        
    def load_model(self,index=0):
        try : 
            trained_model = keras.models.load_model(os.path.join(self.path_model,self.list_trained_models()[index]))
            print(f'\nTrained model successfully loaded : {self.list_trained_models()[index]}')
            return(trained_model)
        except:
            print(f"No existing Trained model found.")
            return(None)
  
    

def train_test_validation_split(
    *arrays: np.ndarray,
    train_ratio: float = 0.7,
    test_ratio: float = 0.1,
    validation_ratio: float = 0.2,
    random_state: Optional[int] = None,
) -> list[np.ndarray]:
    """Split arrays into train, validation, and optional test sets.

    Defaults match the split used in the SPIE 2024 paper (Section 2.3.1):
    training 70 %, validation 20 %, test 10 %.  The return order is
    ``[train, test, val, ...]`` per input array so that the ``val`` slice
    can be passed directly to Keras ``validation_data``.

    Parameters
    ----------
    *arrays:
        One or more arrays of the same length to split consistently.
    train_ratio:
        Fraction of samples assigned to the training set. Defaults to
        ``0.7``.
    test_ratio:
        Fraction of samples assigned to the held-out test set. Defaults to
        ``0.1`` (paper: 10 %).
    validation_ratio:
        Fraction of samples assigned to the validation set used during
        training. Set to ``0`` to skip the split. Defaults to
        ``0.2`` (paper: 20 %).
    random_state:
        Seed for the random number generator (for reproducibility).

    Returns
    -------
    list[numpy.ndarray]
        Interleaved list of splits: ``[train_0, test_0, val_0, train_1, ...]``
        when ``validation_ratio > 0``, or ``[train_0, test_0, ...]`` otherwise.

    Raises
    ------
    ValueError
        If the three ratios do not sum to 1.
    """
    if round(sum([train_ratio, test_ratio, validation_ratio]), 9) != 1.0:
        raise ValueError("The ratios must sum up to 1.")
    # Split each input array into train, test, and validation sets
    train_test_validation = train_test_split(*arrays, test_size=1 - train_ratio,random_state=random_state)
    train , test_validation = train_test_validation[::2], train_test_validation[1::2]
    results = []
    if validation_ratio != 0:
        test_validation = train_test_split(*test_validation, test_size=test_ratio/(test_ratio + validation_ratio),random_state=random_state)
        validation , test = test_validation[::2], test_validation[1::2]
        for i in range(len(train)):
            results+=[train[i], test[i], validation[i]]
        return results
    else:
        for i in range(len(train)):
            results += [train[i], test_validation[i]]
        return results
    


def imshow_comparison(
    X: np.ndarray,
    *extra: np.ndarray,
    titles: list[str] = [],
    n: int = 6,
    random: bool = False,
) -> None:
    """Display side-by-side PSF samples from one or more arrays.

    Parameters
    ----------
    X:
        Primary PSF array of shape ``(n_samples, H, W)``.
    *extra:
        Additional PSF arrays of the same shape (e.g. noisy or denoised).
    titles:
        Row labels, one per array. Must match the total number of arrays
        if provided.
    n:
        Number of PSF columns to display. Defaults to 6.
    random:
        If ``True``, sample *n* PSFs at random; otherwise take the first
        *n*. Defaults to ``False``.
    """
    list_kwargs = [X] + list(extra)
    if len(titles) != len(list_kwargs) and len(titles) != 0:
        raise ValueError("The number of titles must equal the number of datasets.")
    n_rows, n_cols = 1 + len(extra), n
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 2 * (1 + len(extra))))
    # n_rows , n_cols = ( 1, axes.shape[1]) if len(kwargs) == 0 else (axes.shape[1] , axes.shape[0])
    
    for col in range(n_cols):
        for row in range(n_rows):
            try : 
                ax = axes[row,col]
            except :
                ax = axes[col]
            np.random.seed(0)
            list_indexes = [np.random.randint(0,X.shape[0]-1) for i in range(n)]
            im = ax.imshow(list_kwargs[row][list_indexes[col]] if random else list_kwargs[row][col],cmap = 'jet')
            if len(titles)!=0:
                ax.set_ylabel(titles[row] if col==0 else '')
            plt.colorbar(im,ax=ax,fraction=0.046, pad=0.04
                         )
            # ax.set_title(f'PSF {list_indexes[col]}' if random else f'PSF {col}')
    plt.suptitle('Image samples from dataset(s)')
    plt.show()


def diff_plot_psf(
    psf1: np.ndarray,
    psf2: np.ndarray,
    titles: list[str] = ["PSF 1", "PSF 2"],
    return_ax: bool = False,
):
    """Plot two PSFs and their pixel-wise difference using psfcraft.

    Parameters
    ----------
    psf1, psf2:
        2-D PSF arrays to compare.
    titles:
        Labels for the first and second PSF panels.
    return_ax:
        If ``True``, return ``(fig, axes)`` instead of calling
        ``plt.show()``.
    """
    from psfcraft import display_psf  # type: ignore[import-untyped]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, ax in zip(range(3), axes):
        title = titles[i] if i != 2 else "Difference"
        display_psf([psf1, psf2, psf1 - psf2][i], ax=ax, title=title)
    if return_ax:
        return fig, axes
    plt.show()


def diff_plot_psf_2(
    psf1: np.ndarray,
    psf2: np.ndarray,
    titles: list[str] = ["PSF 1", "PSF 2"],
):
    """Plot two PSFs and their difference with a shared colour scale.

    Parameters
    ----------
    psf1, psf2:
        2-D PSF arrays to compare.
    titles:
        Labels for the first and second PSF panels.

    Returns
    -------
    tuple
        ``(fig, axes)`` matplotlib objects.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    data = [psf1, psf2, psf1 - psf2]
    maximum = np.max([np.max(np.abs(d)) for d in data])
    for i, ax, d in zip(range(3), axes, data):
        title = titles[i] if i != 2 else "Difference"
        im = ax.imshow(d, cmap="jet", vmax=maximum)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig, axes

def plot_learning_rate(history,logscale=True,savename=None):
    '''
    Plots the learning rate along the epochs.
    Takes as input the history of the training. ex : history = model.fit(...)
    '''
    from matplotlib import cm
    fig = plt.figure(figsize=(10,5))
    host = fig.add_subplot(111) # host is the main axis
    if logscale:
        host.set_yscale('log')
    par = host.twinx()
    all_keys = list(history.history.keys())
    all_keys_acc , all_keys_loss = [key for key in all_keys if 'acc' in key] , [key for key in all_keys if 'loss' in key]
    for ax,name,cmap,lab in zip([host, par],["loss","accuracy"],['autumn','winter'],['Training loss','Accuracy']):
        keys = all_keys_acc if lab == "Accuracy" else all_keys_loss
        ax.set_xlabel("Epochs") ; ax.set_ylabel(lab)
        colors = cm.get_cmap(cmap, 12)
        for i_cmap,key in zip(list(range(len(keys))),keys):
            p, = ax.plot(history.epoch, history.history[key], 
                            color=colors(np.arange(0,1,1/len(keys))[i_cmap]), 
                            # color=colors(*i_cmap),
                            label=key,
                            
                            )
            if i_cmap == 0:
                ax.yaxis.get_label().set_color(p.get_color())
                ax.yaxis.label.set_color(p.get_color())
                ax.tick_params(axis='y', colors=p.get_color())
        ax.legend(labelcolor='linecolor',loc='upper left' if name == "loss" else 'upper right')

        if name == 'loss':
            ax.spines['left'].set_color('red')
            ax.yaxis.label.set_color('red')
            ax.tick_params(axis='y', colors='red', width=5, which='both')
        
    plt.title('Loss and accuracy along epochs')
    plt.savefig(savename+'.png',dpi=300) if savename!= None else None
    plt.show()

def example_predictions(images,estimations,predictions_test,budget_wfe,savename=None):
    '''
    Plot some predictions of the model on a small sample of the test set
    '''
    N_orders = estimations.shape[1]
    budget_wfe_m = budget_wfe*1e-9
    max_budget = np.max(budget_wfe_m)
    fig, axes = plt.subplots(2, 6, figsize=(20, 6))
    for row in range(axes.shape[0]):
        for col in range(axes.shape[1]):
            i = row*axes.shape[1] + col
            ax = axes[row,col]
            if row%2 == 0:
                ax.imshow(images[col], cmap='jet')
                ax.set(xticks=[], yticks=[])
                # ax.set_title('PSF n°{}'.format(i+1))
                # ax.set_xlabel(str([sci_not(num) for num in list(weights[i])]))
                # ax.set_ylabel('PSF')
            else:
                ax.plot(range(N_orders),estimations[col],label='True',color='g')
                ax.plot(range(N_orders),predictions_test[col],label='Predicted',color='b')
                ax.set_ylim(-1.1,1.1)
                ax.fill_between(range(N_orders),-budget_wfe_m[1:]/max_budget,budget_wfe_m[1:]/max_budget,alpha=0.2,color="red")
                if N_orders<40:
                    ax.set_xticks(range(N_orders),Optical_aberration_names_short[1:N_orders+1],rotation=60)
                    ax.tick_params(axis='both', which='major', labelsize=6)
                ax.set_ylabel('WFE (nm)' if col==0 else '')
                ax.legend(loc='upper right')

                # Adding vertical dotted lines to mark symmetrical orders 
                major_ticks = np.arange(0, N_orders, 1)
                # minor_ticks = np.arange(0, N_orders, 1)

                ax.set_xticks(major_ticks)
                # ax.set_xticks(minor_ticks, minor=True)
                ax.grid(True)
                a = ax.get_xgridlines()
                for i in range(len(a)):
                    if i+1 in Symmetrical_orders_indexes:
                        a[i].set_color('red')
                        a[i].set_linewidth(2)
                        a[i].set_linestyle('--')
    # plt.tight_layout()
    plt.suptitle('Estimated Zernike Polynomials coefficients for random PSFs in the dataset')
    plt.savefig(savename+'.png',dpi=300) if savename!= None else None
    plt.show()

def display_predictions(images,estimations,transp=False,savename=None,ortho=False):
    """
    Subplots showing the estimated vs. true Zernike coefficients for each order.
    """
    N_orders = estimations.shape[1]
    titles = Optical_aberration_names_short[1:]
    n_rows = ceil(N_orders/5)
    n_cols = ceil(N_orders/n_rows)
    
    fig,axes = plt.subplots(n_rows,n_cols,figsize=(20,int(4*n_rows)))
    plt.subplots_adjust(wspace=0.2,hspace=0.2)

    for i,ax in enumerate(axes.flatten()):
        if i>=N_orders :
            ax.axis('off')
        else:
            ax.hist2d(images.T[i], estimations.T[i],
                        # cmap = mymap, 
                        cmap = 'magma', 
                        cmin=1e-20,
                        # bins=int(x.shape[0]/400),
                        bins=50,
                    )
    for row in range(n_rows): 
        for col in range(n_cols):
            try : 
                ax = axes[row,col]
            except:
                ax = axes[col]
            if row*n_cols+col < N_orders:
                ax.set_title(titles[row*n_cols+col],color='white' if transp else 'black')
                ax.plot([-1, 1], [-1, 1], transform=ax.transAxes,linestyle='--',color='green')
                ax.axhline(0,linestyle='--',color='k',linewidth=1)
                ax.axvline(0,linestyle='--',color='k',linewidth=1)
                if ortho : 
                    ax.set_xlim(-1,1) ; ax.set_ylim(-1,1)
                # ax.legend(loc='upper left')
                ax.set_xlabel('True coefficients' if row == n_rows-1 else '',color='white' if transp else 'black')
                ax.set_ylabel('Predicted coefficients' if col == 0 else '',color='white' if transp else 'black')
            else :
                ax.axis('off')
            if transp : 
                ax.tick_params(colors='white')
                ax.spines['bottom'].set_color('white')
                ax.spines['top'].set_color('white')
                ax.spines['left'].set_color('white')
                ax.spines['right'].set_color('white')
                ax.xaxis.label.set_color('white')
    # plt.savefig(image_folder+savename+'_results2.png') if savename != None else None
    # plt.savefig('Results4.png',dpi=300,transparent=transp)
    plt.savefig(savename+'.png',dpi=300) if savename!= None else None
    plt.show()

# def display_predictions_single(x=None,y=None,noll_index=None,excluded_orders = [], amplitude_hist = 0.25,err_type='rmse',savename=None):
#         '''
#         Plots the true vs. predicted coefficients for a given model
#         Shape of x and y should be (n_samples, n_orders) or (n_samples,)
#         For all orders, the colormap will be chosen depending on the Noll Index
#         For a single order, the colormap will be chosen depending on the points density

#         Inputs :
#         - x : true coefficients
#         - y : predicted coefficients
#         - noll_index : Noll index of the order to plot (if None, plot all orders)
#         - excluded_orders : list of orders to exclude from the plot
#         - amplitude_hist : amplitude of the horizontal histogram
#         - err_type : 'std' or 'rms' or 'rmse' or 'sem', value calculated for the error bars of the horizontal histogram (default = 'std' standard deviation, 'sem' = standard error of the mean, 'rms' = root mean square error, 'rmse' = root mean square error)
        
#         '''

#         # ----------------  FIGURE  ------------------------
#         fig = plt.figure(1, figsize=(5,5))
#         import matplotlib.gridspec as gridspec 
#         from matplotlib.colorbar import Colorbar ; import matplotlib as mpl
#         gs = gridspec.GridSpec(2,2, height_ratios=[1,0.2], width_ratios=[1,0.07])
#         gs.update(left=0.05, right=0.95, bottom=0.08, top=0.93, wspace=0.08, hspace=0.09)

#         # x = x.T ; y = y.T # shape (n_orders, n_samples)
#         x , y = x.T , y.T
#         N_orders = x.shape[1]
#         # N_orders = x.shape[0] if len(x.shape)>1 else 1
#         # print(N_orders)
#         multi_order = False if noll_index!=None else True
#         if not multi_order:
#             x , y = x[noll_index-1] , y[noll_index-1]
#         # print(multi_order)
#         cmap = mpl.colormaps['magma']

#         ax1 = plt.subplot(gs[0,0])
#         # ----------------  SCATTER PLOT  ------------------------
#         if multi_order:
#             # for i,index in enumerate([index for index in range(N_orders) if index not in excluded_orders]):
#             for i,index in enumerate([index for index in range(N_orders)]):
#                 ax1.scatter(x[index],y[index],
#                     s=2,
#                     color=cmap(np.linspace(0, 1, N_orders))[index],
#                     alpha=0.3
#                     )
#             plt1 = [0]
#         else : 
#             plt1 = ax1.hist2d(x, y, 
#                             # cmap = mymap, 
#                             cmap = 'magma', 
#                             cmin=1e-20,
#                             # bins=int(x.shape[0]/400),
#                             bins=50,
#                         )
#         ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
#         ax1.axhline(0,linestyle='--',color='k',linewidth=1)
#         ax1.axvline(0,linestyle='--',color='k',linewidth=1)
#         ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
#         ax1.grid(True)
#         ax1.set_xlim([-1,1]) ; ax1.set_ylim([-1,1])
#         ax1.set_xlabel(r' ') 
#         ax1.set_ylabel(r'Predicted coefficients')
#         ax1.tick_params(axis='both', which='both', length=0)

#         if len(plt1) == 4: # If we have a 2D histogram
#             mappable = plt1[3]
#         else : 
#             mappable = plt1 # If we have a scatter plot
#         # ax1.set(aspect='equal')

#         if multi_order:
#             norm = mpl.colors.BoundaryNorm(range(N_orders+1), cmap.N)
#             mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
#             labels = [1+1+i for i in range(N_orders)] # Shifted from 0 to 2 because Piston is removed
#             ticks = np.arange(0+0.5,N_orders+0.5,1)

#         # ----------------  COLOR BAR  ---------------------------
#         ax2 = plt.subplot(gs[0,1])
#         cb = Colorbar(ax = ax2, mappable = mappable, orientation = 'vertical', ticklocation = 'right',label="Noll Index" if multi_order else "Number of points per pixel")
#         if multi_order:
#             cb.set_ticks(ticks=ticks,labels=labels)
        
#         ax1h = plt.subplot(gs[1,0])
#         ax1h.set_xlabel(r'True coefficients')

#         def plot_std_mean_hist(ax,bin_width=0.1):
#             # ----------------  ERROR BAR PLOT  ---------------------
#             # bin_width = 0.05
#             num_bins = int(2/bin_width)
#             true_vals = x
#             predicted_vals = y
#             bin_edges = np.linspace(-1, 1, num_bins+1)
#             true_bins = np.digitize(true_vals, bin_edges) # shape (n_samples,) with values between 1 and num_bins+1 to make x values match with intervals
            
#             # predicted_bins = np.digitize(predicted_vals, bin_edges)
#             mean_diffs = np.array([np.mean(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
#             std_diffs = np.array([np.std(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
#             bin_centers = np.linspace(-1+bin_width/2, 1-bin_width/2, num_bins)

#             x_rms = np.array([np.sqrt(np.mean((true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
#             x_rmse = np.array([np.sqrt(np.mean((predicted_vals[true_bins==i] - true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
#             x_sem = np.array([np.std(true_vals[true_bins==i])/np.sqrt(np.sum(true_bins==i)) for i in range(1, num_bins+1)])

#             ax.errorbar(bin_centers, mean_diffs, 
#                         # xerr=bin_width/2,
#                         yerr=std_diffs if err_type=='std' else (x_rms if err_type=='rms' else (x_rmse if err_type=='rmse' else x_sem)), 
#                         fmt='o', 
#                         ecolor='red', elinewidth=2, capsize=1, 
#                         #  barsabove=False, lolims=False, uplims=False, xlolims=False, xuplims=False, 
#                         #  errorevery=1, capthick=None,
#                         label='Mean & Std' if err_type=='std' else ('Mean & RMS' if err_type=='rms' else ('Mean & RMSE' if err_type=='rmse' else 'Mean & SEM')),
#                         )                  
        
#             ax.axhline(0, color='k', linestyle='--')
#             ax.fill_between(bin_centers,mean_diffs-std_diffs, mean_diffs+std_diffs,alpha=0.3,
#                             label=u"Mean \u00B1 STD",
#                             )
#             # ax1t.legend(loc='upper right')
#             ax.set_ylabel(r'Prediction error')
#             ax.set_xlim(-1,1)
#             # ax.set_ylim(-amplitude_hist,amplitude_hist)
#             yabs_max = abs(max(ax.get_ylim(), key=abs))
#             ax.set_ylim(ymin=-yabs_max, ymax=yabs_max)  
#             ax.grid(True)
#             ax.set_xticklabels([])
#             ax.legend(bbox_to_anchor=(1.01, 0.95))

#         plot_std_mean_hist(ax1h)

#         title = 'Predicted vs. True coefficients'
#         ax1.set_title(title+f' (N = {noll_index}, {Optical_aberration_names_short[noll_index-1]})' if not multi_order else title+' (all orders)',fontsize=14)
        
#         plt.savefig(savename+'.png',dpi=300) if savename!= None else None
#         plt.show()

def display_predictions_single(x=None,y=None,noll_index=None,excluded_orders = [], amplitude_hist = 0.25,err_type='rmse',savename=None):
        '''
        Plots the true vs. predicted coefficients for a given model
        Shape of x and y should be (n_samples, n_orders) or (n_samples,)
        For all orders, the colormap will be chosen depending on the Noll Index
        For a single order, the colormap will be chosen depending on the points density

        Inputs :
        - x : true coefficients
        - y : predicted coefficients
        - noll_index : Noll index of the order to plot (if None, plot all orders)
        - excluded_orders : list of orders to exclude from the plot
        - amplitude_hist : amplitude of the horizontal histogram
        - err_type : 'std' or 'rms' or 'rmse' or 'sem', value calculated for the error bars of the horizontal histogram (default = 'std' standard deviation, 'sem' = standard error of the mean, 'rms' = root mean square error, 'rmse' = root mean square error)
        
        '''

        # ----------------  FIGURE  ------------------------
        fig = plt.figure(1, figsize=(18,4))
        import matplotlib.gridspec as gridspec 
        from matplotlib.colorbar import Colorbar ; import matplotlib as mpl
        gs = gridspec.GridSpec(2,2, height_ratios=[1,0.2], width_ratios=[1,0.07])
        gs.update(left=0.05, right=0.95, bottom=0.08, top=0.93, wspace=0.08, hspace=0.09)

        N_orders = x.shape[1]
        # N_orders = x.shape[0] if len(x.shape)>1 else 1
        # print(N_orders)

        x , y = x.T , y.T
        multi_order = False if noll_index!=None else True
        if not multi_order:
            x , y = x[noll_index-1] , y[noll_index-1]
        # print(multi_order)
        cmap = mpl.colormaps['magma']

        ax1 = plt.subplot(gs[0,0])
        # ----------------  SCATTER PLOT  ------------------------
        if multi_order:
            # for i,index in enumerate([index for index in range(N_orders) if index not in excluded_orders]):
            for i,index in enumerate([index for index in range(N_orders)]):
                ax1.scatter(x[index],y[index],
                    s=2,
                    # s=100,
                    color=cmap(np.linspace(0, 1, N_orders))[index],
                    alpha=0.3
                    )
            plt1 = [0]
        else : 
            plt1 = ax1.hist2d(x, y, 
                            # cmap = mymap, 
                            cmap = 'magma', 
                            cmin=1e-20,
                            # bins=int(x.shape[0]/400),
                            bins=50,
                        )
        ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
        ax1.axhline(0,linestyle='--',color='k',linewidth=1)
        ax1.axvline(0,linestyle='--',color='k',linewidth=1)
        ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
        ax1.grid(True)
        ax1.set_xlim([-1,1]) ; ax1.set_ylim([-1,1])
        ax1.set_xlabel(r' ') 
        ax1.set_ylabel(r'Predicted coefficients')
        ax1.tick_params(axis='both', which='both', length=0)

        if len(plt1) == 4: # If we have a 2D histogram
            mappable = plt1[3]
        else : 
            mappable = plt1 # If we have a scatter plot
        # ax1.set(aspect='equal')

        if multi_order:
            norm = mpl.colors.BoundaryNorm(range(N_orders+1), cmap.N)
            mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            labels = [1+1+i for i in range(N_orders)] # Shifted from 0 to 2 because Piston is removed
            ticks = np.arange(0+0.5,N_orders+0.5,1)

        # ----------------  COLOR BAR  ---------------------------
        ax2 = plt.subplot(gs[0,1])
        cb = Colorbar(ax = ax2, mappable = mappable, orientation = 'vertical', ticklocation = 'right',label="Noll Index" if multi_order else "Number of points per pixel")
        if multi_order:
            cb.set_ticks(ticks=ticks,labels=labels)
        
        ax1h = plt.subplot(gs[1,0])
        ax1h.set_xlabel(r'True coefficients')

        def plot_std_mean_hist(ax,bin_width=0.1):
            # ----------------  ERROR BAR PLOT  ---------------------
            # bin_width = 0.05
            num_bins = int(2/bin_width)+1
            true_vals = x
            predicted_vals = y
            bin_edges = np.linspace(-1, 1, num_bins+1)
            true_bins = np.digitize(true_vals, bin_edges) # shape (n_samples,) with values between 1 and num_bins+1 to make x values match with intervals
            
            # predicted_bins = np.digitize(predicted_vals, bin_edges)
            mean_diffs = np.array([np.mean(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
            std_diffs = np.array([np.std(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
            bin_centers = np.linspace(-1+bin_width/2, 1-bin_width/2, num_bins)

            x_rms = np.array([np.sqrt(np.mean((true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
            x_rmse = np.array([np.sqrt(np.mean((predicted_vals[true_bins==i] - true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
            x_sem = np.array([np.std(true_vals[true_bins==i])/np.sqrt(np.sum(true_bins==i)) for i in range(1, num_bins+1)])

            ax.errorbar(bin_centers, mean_diffs, 
                        # xerr=bin_width/2,
                        yerr=std_diffs if err_type=='std' else (x_rms if err_type=='rms' else (x_rmse if err_type=='rmse' else x_sem)), 
                        fmt='o', 
                        ecolor='red', elinewidth=2, capsize=1, 
                        #  barsabove=False, lolims=False, uplims=False, xlolims=False, xuplims=False, 
                        #  errorevery=1, capthick=None,
                        label='Mean & Std' if err_type=='std' else ('Mean & RMS' if err_type=='rms' else ('Mean & RMSE' if err_type=='rmse' else 'Mean & SEM')),
                        )                  
        
            ax.axhline(0, color='k', linestyle='--')
            ax.fill_between(bin_centers,mean_diffs-std_diffs, mean_diffs+std_diffs,alpha=0.3,
                            label=u"Mean \u00B1 STD",
                            )
            # ax1t.legend(loc='upper right')
            ax.set_ylabel(r'Prediction error')
            ax.set_xlim(-1,1)
            # ax.set_ylim(-amplitude_hist,amplitude_hist)
            yabs_max = abs(max(ax.get_ylim(), key=abs))
            ax.set_ylim(ymin=-yabs_max, ymax=yabs_max)  
            ax.grid(True)
            ax.set_xticklabels([])
            ax.legend(bbox_to_anchor=(1.01, 0.95))

        plot_std_mean_hist(ax1h)

        # title = 'Comparison of true and predicted coefficients'
        # ax1.set_title(title+f' (N = {noll_index}, {Optical_aberration_names_short[noll_index-1]})' if not multi_order else title+' (all orders)',
        #             #   fontsize=14
        #               )
        plt.subplots_adjust(wspace=0.2,hspace=0.4)
        plt.savefig(savename+'.png',dpi=300) if savename!= None else None
        plt.show()
