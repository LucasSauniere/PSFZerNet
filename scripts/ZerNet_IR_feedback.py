import sys 
sys.path.append('/share/users/zoubian/psfzernet') # need to do something about this
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split , imshow_comparison, plot_learning_rate
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Flatten, Dense, Add
from keras.models import Model
from psfzernet.utils import example_predictions , display_predictions
import matplotlib.pyplot as plt
import numpy as np

import mlflow

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

n_epochs = 100
filename = list_datasets(optics_name='NewtonianTelescope',optics_version="1_N")[0] # Added the "_N" so that it doesn't take into account the filenames with v1_1, v1_2, etc.
database = PSF_Reader(filename_psfs=filename, oversampled = False, scale = 1)

# instead of loading psfzernet.modules.keras.models.ZerNet
# set up a custom model


def create_inception_module(x, n_filters):
    # 1x1 conv
    conv1 = Conv2D(n_filters, (1, 1), padding='same', activation='relu')(x)
    # 3x3 conv
    conv3 = Conv2D(n_filters, (3, 3), padding='same', activation='relu')(x)
    # 5x5 conv
    conv5 = Conv2D(n_filters, (5, 5), padding='same', activation='relu')(x)
    # 3x3 max pooling
    pool = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(x)
    # concatenate filters
    out = concatenate([conv1, conv3, conv5, pool], axis=-1)
    return out

def ZerNet_model(img_size, N_orders, n_filters_conv=10, n_filters_dense=10, final_activation='tanh',
                 updown_sample=0, feedback_loops=0):
    input_img = Input(shape=(img_size, img_size, 1))

    if feedback_loops > 0:
        feedback_input_img = Input(shape=(img_size, img_size, 1))
        x = Add()([input_img, feedback_input_img])  # Combine initial and feedback inputs
    else:
        x = input_img

    # Upscaling
    if updown_sample > 0:
        for _ in range(updown_sample):
            x = UpSampling2D(size=(2, 2))(x)

    # Inception module
    x = create_inception_module(x, n_filters_conv)
    x = create_inception_module(x, n_filters_conv)

    # Downscaling
    if updown_sample > 0:
        for _ in range(updown_sample):
            x = MaxPooling2D(pool_size=(2, 2))(x)

    # Flatten for parameter prediction
    flat_1 = Flatten()(x)
    dense = Dense(10*n_filters_dense, activation='relu')(flat_1)
    dense = Dense(5*n_filters_dense, activation='relu')(dense)
    params_output = Dense(N_orders, activation=final_activation)(dense)

    # Convolution to create denoised image output
    denoised_output = Conv2D(1, (3, 3), padding='same', activation='relu')(x)

    if feedback_loops > 0:
        final_model = Model(inputs=[input_img, feedback_input_img], outputs=params_output)
    else:
        final_model = Model(inputs=input_img, outputs=params_output)

    return final_model

SNRList = [10,20,30,40,50,60,70,80,90,100]
results = []

# set up mlflow
mlflow.set_tracking_uri("file:/share/users/zoubian/mlruns")
mlflow.set_experiment("ZerNet Feedback")

for SNR in SNRList:
    mlflow.start_run(run_name=f"SNR_{SNR}")
    mlflow.log_param("SNR", SNR)
    mlflow.log_param("n_epochs", n_epochs)
    mlflow.log_param("filename", filename)
    mlflow.log_param("n_filters_conv", 10)
    mlflow.log_param("n_filters_dense", 10)
    mlflow.log_param("final_activation", 'tanh')
    mlflow.log_param("updown_sample", 2)
    mlflow.log_param("feedback_loops", 2)
    mlflow.log_param("train_ratio", 0.7)
    mlflow.log_param("test_ratio", 0.1)
    mlflow.log_param("validation_ratio", 0.2)
    mlflow.log_param("random_state", 1)
    mlflow.log_param("optimizer", 'adam')
    mlflow.log_param("loss", 'mse')
    mlflow.log_param("metrics", ['accuracy'])
    mlflow.keras.autolog()

    X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
    x_train, x_test, x_val, y_train, y_test, y_val = train_test_validation_split(X_noisy_N, Y_N,train_ratio=0.7, test_ratio=0.1, validation_ratio=0.2,random_state=1)
    model = ZerNet_model(
        img_size= database.size_psf,
        N_orders= database.n_orders - database.min_J,
        n_filters_conv= 10,
        n_filters_dense= 10,
        final_activation= 'tanh',
        updown_sample= 2,
        feedback_loops= 2
    )
    model.compile(optimizer='adam',
                loss='mse',
                metrics=['accuracy'],
                run_eagerly=False
                )
    feedback_input_train = np.zeros_like(x_train)
    feedback_input_val = np.zeros_like(x_val)
    history_model = model.fit([x_train, feedback_input_train],
                               y_train, epochs=n_epochs, batch_size=32,
                               validation_data=([x_val, feedback_input_val], y_val)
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
