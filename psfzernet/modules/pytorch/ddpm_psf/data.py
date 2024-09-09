from psfzernet.utils import PSF_Reader, train_test_validation_split
import os

# Environment variable pointing where the datasets and models are stored.
# global_path = "/datadec/cppm/sauniere/"
global_path = os.environ.get('GLOBAL_PATH')

get_path_data = lambda optics_name,optics_version : os.path.join(global_path,"PSFCraft",optics_name,'v'+optics_version)
get_path_model = lambda optics_name,optics_version : os.path.join(global_path,"PSFZerNet",optics_name,'v'+optics_version)

import re
def get_opticsname_version(dataset_name):
    pattern = r"^([a-zA-Z]+)_(v\d+(_\d+)?)_N\d+.*"
    match = re.match(pattern, dataset_name)
    if match:
        optics_name = match.group(1)
        optics_version = match.group(2)[1:]  # Remove the 'v'
        return optics_name, optics_version
    else:
        return None, None

def list_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism='', base_path=os.path.join(global_path,"PSFCraft")):
    """
    List all the datasets that match the given parameters. If no parameters are given, all datasets are listed.
    
    Parameters:
    - optics_name (str): Name of the optics, e.g., 'NewtonianTelescope'
    - optics_version (str): Version of the dataset, e.g., 'v1_3'
    - psf_size (str): PSF size parameter, e.g., 'N32'
    - num_psfs (str): Number of PSFs, e.g., 'P1e5'
    - N_orders (str): N Orders, e.g., 'J28'
    - chromatism (str): Chromatism, e.g., 'ChM_W1000nm'
    - base_path (str): The base path where the datasets are stored.
    
    Returns:
    - List of datasets that match the criteria.
    """
    
    # Store input parameters with their corresponding prefix
    parameters = {
        'optics_name': optics_name,
        'optics_version': f'_v{optics_version}',
        'psf_size': f'_N{psf_size}',
        'num_psfs': f'_P{num_psfs}',
        'N_orders': f'_J{N_orders}',
        'chromatism': f'_ChM_W{chromatism}',
    }
    
    # Helper function to check if a file matches the criteria
    def is_match(filename):
        for key, value in parameters.items():
            if value and value not in filename:
                return False
        return True

    # Collect all matching filenames
    matching_files = []
    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith('.hdf5') and is_match(file):
                matching_files.append(os.path.join(root, file))

    # Provide user feedback if no files are found
    if not matching_files:
        print('No matching datasets found with the given parameters.')
        return []
    
    return matching_files

import os ; import re ; from collections import defaultdict

def display_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism='', base_path=os.path.join(global_path, "PSFCraft")):
    """
    Display the datasets in a nicely formatted way.
    
    Parameters:
    - optics_name (str): Name of the optics, e.g., 'NewtonianTelescope'
    - optics_version (str): Version of the dataset, e.g., 'v1_3'
    - psf_size (str): PSF size parameter, e.g., 'N32'
    - num_psfs (str): Number of PSFs, e.g., 'P1e5'
    - N_orders (str): N Orders, e.g., 'J28'
    - chromatism (str): Chromatism, e.g., 'ChM_W1000nm'
    - base_path (str): The base path where the datasets are stored.
    
    Returns:
    - None
    """
    
    datasets = list_datasets(optics_name, optics_version, psf_size, num_psfs, N_orders, chromatism, base_path)
    
    if not datasets:
        print('No datasets available.')
        return
    print("""\
                  _           _ _      _    _          _      _                _       
                 /_\__ ____ _(_) |__ _| |__| |___   __| |__ _| |_ __ _ ___ ___| |_ ___ 
                / _ \ V / _` | | / _` | '_ \ / -_) / _` / _` |  _/ _` (_-</ -_)  _(_-< 
               /_/ \_\_/\__,_|_|_\__,_|_.__/_\___| \__,_\__,_|\__\__,_/__/\___|\__/__/                                          
          """)
    print(f"{'Optics Name':<20} | {'Version':<8} | {'PSF Size':<8} | {'Num PSFs':<8} | {'N Orders':<8} | {'Chromatism':<15}")
    print('-' * 100)
    
    pattern = re.compile(r'(?P<optics_name>.+?)_v(?P<version>.+?)_N(?P<psf_size>.+?)_P(?P<num_psfs>.+?)_J(?P<N_orders>.+?)_ChM_W(?P<chromatism>.+?)\.hdf5')
    
    grouped_datasets = defaultdict(list)
    
    for dataset in datasets:
        filename = os.path.basename(dataset)
        match = pattern.match(filename)
        if match:
            key = (match.group('optics_name'), match.group('version'), match.group('psf_size'), match.group('num_psfs'), match.group('N_orders'))
            wavelength = match.group('chromatism').replace('nm', '')
            grouped_datasets[key].append(int(wavelength))
    
    sorted_keys = sorted(grouped_datasets.keys())
    
    for key in sorted_keys:
        optics_name, version, psf_size, num_psfs, N_orders = key
        wavelengths = sorted(grouped_datasets[key])
        wavelengths_str = ', '.join(map(str, wavelengths))
        print(f"{optics_name:<20} | {version:<8} | {psf_size:<8} | {num_psfs:<8} | {N_orders:<8} | {wavelengths_str:<15}")


# # Load data
# filenames = list_datasets(optics_name="NewtonianTelescope", optics_version="1_3", N_orders="21")
# filename = filenames[0].split("/")[-1]
# database = PSF_Reader(filename_psfs=filename, oversampled=False, scale=1)
# SNR = None
# X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
# x_train, x_test, x_val, x_train_noisy, x_test_noisy, x_val_noisy = train_test_validation_split(X_N, X_noisy_N, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1, random_state=1)


# def 