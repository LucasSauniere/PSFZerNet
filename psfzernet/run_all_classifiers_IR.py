import sys 
sys.path.append('..')
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split

# filename = 'NewtonianTelescope_v1_5_N32_P1e5_J28_ChM_W200nm.hdf5'
filenames = []
for version in [1]:
    filenames = list_datasets(optics_name='NewtonianTelescope', optics_version=str(version), psf_size='', num_psfs='1e5', N_orders='', chromatism='')

    for filename in filenames :
        
        if 'v1_N' in filename:
            print(filename)
            for bool_abs in [False,True]:
                break
                # database = PSF_Reader(filename_psfs=filename, oversampled = False, scale = 1)
                # SNR = 50
                # X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)

                # # x_train, x_test, x_val, y_train, y_test, y_val = train_test_validation_split(X_N, Y_abs_N,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)
                # x_train, x_test, x_val, y_train, y_test, y_val, y_train_abs, y_test_abs, y_val_abs = train_test_validation_split(X_N, Y_N, Y_abs_N,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)

                # from psfzernet.modules.keras.models.ZerNet import get_model as ZerNet_model

                # model = ZerNet_model(
                #     img_size= database.size_psf,
                #     N_orders= database.n_orders - database.min_J,
                #     n_filters_conv= 10,
                #     n_filters_dense= 10,
                #     final_activation= 'tanh'
                # )

                # model.compile(optimizer='adam',
                #                 loss='mse',
                #                 metrics=['accuracy'],
                #                 run_eagerly=False
                #                 )
                # history_model = model.fit(x_train, y_train_abs if bool_abs else y_train, epochs=20, 
                #                         batch_size=64,
                #                         validation_data=(x_val, y_val_abs if bool_abs else y_val)
                #                         )

                # from psfzernet.utils import PSF_ZerNet
                # zernet = PSF_ZerNet(database,show_saved_models=False)

                # zernet.save_model(model,prefix="Abs" if bool_abs else "")

                # # break