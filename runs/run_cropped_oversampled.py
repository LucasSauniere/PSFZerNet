import sys 
sys.path.append('../psfzernet')
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split , imshow_comparison, plot_learning_rate 

# filename = list_datasets(optics_name='NewtonianTelescope',optics_version="1_N")[0] # Added the "_N" so that it doesn't take into account the filenames with v1_1, v1_2, etc.
filename = 'NewtonianTelescope_v1_N32_P1e5_J28_ChM_W926nm.hdf5'

database = PSF_Reader(filename_psfs=filename, oversampled = True, scale = 1)
SNR = 50
X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)

from multiprocessing import Pool

def crop_psf(psf):
    """
    Crop a PSF image around the center.
    """
    size = psf.shape[0]  # Assuming square PSFs
    crop_size = 32  # Adjust the crop size as needed
    # Calculate the indices for cropping
    start = (size - crop_size) // 2
    end = start + crop_size
    # Crop the PSF
    cropped_psf = psf[start:end, start:end]
    return cropped_psf

def process_chunk(chunk):
    """
    Process a chunk of PSFs and return cropped PSFs.
    """
    cropped_psfs = []
    for psf in chunk:
        cropped_psf = crop_psf(psf)
        cropped_psfs.append(cropped_psf)
    return cropped_psfs

# Generate synthetic PSF dataset
N = X_N.shape[0]
size_psf = 128
psf_dataset = X_N

# Split the dataset into chunks (adjust chunk size as needed)
num_chunks = 50
chunk_size = N // num_chunks
chunks = [psf_dataset[i:i+chunk_size] for i in range(0, N, chunk_size)]

# Process chunks in parallel
with Pool(num_chunks) as pool:
    cropped_psfs_chunks = pool.map(process_chunk, chunks)

# Flatten the list of lists into a single list
cropped_psfs = [psf for chunk in cropped_psfs_chunks for psf in chunk]
import numpy as np 
# Convert the list of cropped PSFs into a numpy array
cropped_psfs = np.array(cropped_psfs)


x_train, x_test, x_val, y_train, y_test, y_val, y_train_abs, y_test_abs, y_val_abs = train_test_validation_split(cropped_psfs, Y_N, Y_abs_N,train_ratio=0.7, test_ratio=0.1, validation_ratio=0.2,random_state=1)

from psfzernet.modules.keras.models.ZerNet import get_model as ZerNet_model

model = ZerNet_model(
    img_size= database.size_psf,
    N_orders= database.n_orders - database.min_J,
    n_filters_conv= 10,
    n_filters_dense= 10,
    final_activation= 'tanh'
)

model.compile(optimizer='adam',
                loss='mse',
                metrics=['accuracy'],
                run_eagerly=False
                )
history_model = model.fit(x_train, y_train, epochs=10, 
                batch_size=64,
                validation_data=(x_val, y_val)
                )

from psfzernet.utils import PSF_ZerNet
zernet = PSF_ZerNet(database,show_saved_models=True)

# zernet.save_model(model,prefix='OvCrop')