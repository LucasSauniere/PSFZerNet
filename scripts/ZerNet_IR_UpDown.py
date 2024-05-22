import sys 
sys.path.append('/share/users/zoubian/psfzernet') # need to do something about this
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split , imshow_comparison, plot_learning_rate
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Flatten, Dense
from keras.models import Model
from psfzernet.utils import example_predictions , display_predictions
import matplotlib.pyplot as plt
import mlflow

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

n_epochs = 100
filename = list_datasets(optics_name='NewtonianTelescope',optics_version="1_N")[0] # Added the "_N" so that it doesn't take into account the filenames with v1_1, v1_2, etc.
database = PSF_Reader(filename_psfs=filename, oversampled = False, scale = 1)

# instead of loading psfzernet.modules.keras.models.ZerNet
# set up a custom model

def ZerNet_model(img_size, N_orders, n_filters_conv=10, n_filters_dense=10, final_activation='tanh', updown_sample=0):
    input_img = Input(shape=(img_size, img_size, 1))

    # Upsampling before processing if specified
    x = input_img
    for _ in range(updown_sample):
        x = UpSampling2D(size=(2, 2))(x)

    # 1st layer
    layer_1 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(x)
    layer_1 = Conv2D(n_filters_conv*2, (3, 3), padding='same', activation='relu')(layer_1)

    layer_2 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(x)
    layer_2 = Conv2D(n_filters_conv*2, (5, 5), padding='same', activation='relu')(layer_2)

    layer_3 = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(x)
    layer_3 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(layer_3)

    mid_1 = concatenate([layer_1, layer_2, layer_3], axis=3)

    # Additional layers
    layer_4 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(mid_1)
    layer_4 = Conv2D(n_filters_conv*2, (3, 3), padding='same', activation='relu')(layer_4)

    layer_5 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(mid_1)
    layer_5 = Conv2D(n_filters_conv*2, (5, 5), padding='same', activation='relu')(layer_5)

    layer_6 = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(mid_1)
    layer_6 = Conv2D(n_filters_conv*2, (1, 1), padding='same', activation='relu')(layer_6)

    mid_2 = concatenate([layer_4, layer_5, layer_6], axis=3)

    # Downsampling after processing if specified
    for _ in range(updown_sample):
        mid_2 = MaxPooling2D((2, 2))(mid_2)

    flat_1 = Flatten()(mid_2)
    
    dense = Dense(10*n_filters_dense, activation='relu')(flat_1)
    dense = Dense(5*n_filters_dense, activation='relu')(dense)
    output = Dense(N_orders, activation=final_activation)(dense)

    model = Model(inputs=[input_img], outputs=output)
    model._name = 'ZerNet'

    return model

SNRList = [10,20,30,40,50,60,70,80,90,100]
results = []

# set up mlflow
mlflow.set_tracking_uri("file:/share/users/zoubian/mlruns")
mlflow.set_experiment("ZerNet UpDown Sample")

for SNR in SNRList:
    mlflow.start_run(run_name=f"SNR_{SNR}")
    mlflow.log_param("SNR", SNR)
    mlflow.log_param("n_epochs", n_epochs)
    mlflow.log_param("filename", filename)
    mlflow.log_param("n_filters_conv", 10)
    mlflow.log_param("n_filters_dense", 10)
    mlflow.log_param("final_activation", 'tanh')
    mlflow.log_param("updown_sample", 2)
    mlflow.log_param("train_ratio", 0.7)
    mlflow.log_param("test_ratio", 0.2)
    mlflow.log_param("validation_ratio", 0.1)
    mlflow.log_param("random_state", 1)
    mlflow.log_param("optimizer", 'adam')
    mlflow.log_param("loss", 'mse')
    mlflow.log_param("metrics", ['accuracy'])
    mlflow.keras.autolog()

    X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
    x_train, x_test, x_val, y_train, y_test, y_val, y_train_abs, y_test_abs, y_val_abs = train_test_validation_split(X_noisy_N, Y_N, Y_abs_N,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)
    model = ZerNet_model(
        img_size= database.size_psf,
        N_orders= database.n_orders - database.min_J,
        n_filters_conv= 10,
        n_filters_dense= 10,
        final_activation= 'tanh',
        updown_sample= 2
    )
    model.compile(optimizer='adam',
                loss='mse',
                metrics=['accuracy'],
                run_eagerly=False
                )
    history_model = model.fit(x_train, y_train, epochs=n_epochs,
                              batch_size=64,
                            validation_data=(x_val, y_val)
                            )
    mlflow.end_run()
    results.append(model.evaluate(x_test, y_test))

fig, ax1 = plt.subplots()

color = 'tab:red'
ax1.set_xlabel('SNR')
ax1.set_ylabel('Loss', color=color)
ax1.plot(SNRList, [result[0] for result in results], color=color)
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis

color = 'tab:blue'
ax2.set_ylabel('Accuracy', color=color)  # we already handled the x-label with ax1
ax2.plot(SNRList, [result[1] for result in results], color=color)
ax2.tick_params(axis='y', labelcolor=color)

plt.grid()
fig.tight_layout()  # otherwise the right y-label is slightly clipped
plt.savefig("ZerNet_IR_UpDown.png")
