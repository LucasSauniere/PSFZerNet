import sys 
sys.path.append('../psfzernet')
from psfzernet.utils import  PSF_Reader , train_test_validation_split

filename = 'NewtonianTelescope_v1_N32_P1e5_J28_ChM_W600nm.hdf5'
database = PSF_Reader(filename_psfs=filename, oversampled = False, scale = 1)
SNR = 50
X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)

x_train, x_test, x_val, x_train_noisy, x_test_noisy, x_val_noisy, y_train, y_test, y_val = train_test_validation_split(X_N, X_noisy_N , Y_abs_N,train_ratio=0.7, test_ratio=0.1, validation_ratio=0.2,random_state=1)

from psfzernet.modules.keras.models.AE_Denoiser import get_model as AE_Model

model = AE_Model(
    img_size= database.size_psf,
)

model.compile(optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy'],
            )
history_model = model.fit(
    x_train_noisy,
    x_train,
    epochs=50,
    batch_size=32,
    # shuffle=True,
    validation_data=(
        x_val_noisy,
        x_val, 
        ),
)

from psfzernet.utils import PSF_ZerNet
zernet = PSF_ZerNet(database,show_saved_models=False)

zernet.save_model(model)