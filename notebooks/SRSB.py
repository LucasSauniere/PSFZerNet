import sys 
sys.path.append('..')
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split , imshow_comparison, plot_learning_rate 

# filename = list_datasets(optics_name='NewtonianTelescope',optics_version="1_N")[0] # Added the "_N" so that it doesn't take into account the filenames with v1_1, v1_2, etc.
filename = 'NewtonianTelescope_v1_N32_P1e5_J28_ChM_W926nm.hdf5'

SNR = 50
database = PSF_Reader(filename_psfs=filename, oversampled = True, scale = 0.01)
X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
# x_train, x_test, x_val, y_train, y_test, y_val, y_train_abs, y_test_abs, y_val_abs = train_test_validation_split(X_N, Y_N, Y_abs_N,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)

x_train, x_test, x_val, x_train_noisy, x_test_noisy, x_val_noisy = \
    train_test_validation_split(X_N, X_noisy_N,\
                                train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,\
                                    random_state=1)
# for data in [x_train, x_test, x_val]:
#     data = data[..., tf.newaxis]
# x_train, x_test, x_val = x_train[..., tf.newaxis], x_test[..., tf.newaxis], x_val[..., tf.newaxis]

x_train, x_test, x_val, x_train_noisy, x_test_noisy, x_val_noisy = \
    train_test_validation_split(X_N, X_noisy_N,\
                                train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,\
                                    random_state=1)
# for data in [x_train, x_test, x_val]:
#     data = data[..., tf.newaxis]
# x_train, x_test, x_val = x_train[..., tf.newaxis], x_test[..., tf.newaxis], x_val[..., tf.newaxis]

x_train_over, x_test_over, x_val_over = x_train.copy(), x_test.copy(), x_val.copy()
# x_train_over, x_test_over, x_val_over = x_train.copy()[..., tf.newaxis], x_test.copy()[..., tf.newaxis], x_val.copy()[..., tf.newaxis]

# x_train = tf.image.resize(x_train, [32,32])
# x_test = tf.image.resize(x_test, [32,32])
# x_val = tf.image.resize(x_val, [32,32])

# Print the shape of x_train_over and x_train and specify which 
print('Over Train',x_train_over.shape,'Train',x_train.shape)


dataset_train = tf.data.Dataset.from_tensor_slices((x_train, x_train_over))
dataset_test = tf.data.Dataset.from_tensor_slices((x_test, x_test_over))
dataset_val = tf.data.Dataset.from_tensor_slices((x_val, x_val_over))