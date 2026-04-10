import sys 
sys.path.append('..')
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split , imshow_comparison, plot_learning_rate 


# for wavelength in list(range(200,1200,200)):
for wavelength in [200,1000]:
    filename = 'NewtonianTelescope_v0_N32_P1e5_J28_ChM_W{}nm.hdf5'.format(wavelength)
    database = PSF_Reader(filename_psfs=filename, oversampled = False, scale = 1)
    SNR = None
    X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)

    x_train, x_test, x_val, y_train, y_test, y_val = train_test_validation_split(X_N, Y_abs_N,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)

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
    history_model = model.fit(x_train, y_train, epochs=40, 
                            batch_size=64,
                            validation_data=(x_val, y_val)
                            )

    plot_learning_rate(history_model,savename="/renoir/sauniere/Desktop/Thesis/Modules/psfzernet/data/plots/Loss_accuracy_{}".format(wavelength))