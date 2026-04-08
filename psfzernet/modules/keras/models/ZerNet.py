

from keras import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, concatenate


def get_model(img_size, N_orders,n_filters_conv=10,n_filters_dense=10,final_activation='tanh'):
    input_img = Input(shape=(img_size, img_size, 1))

    # 1st layer
    layer_1 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(input_img)
    layer_1 = Conv2D(n_filters_conv*2, (3, 3), padding='same', activation='relu')(layer_1)

    layer_2 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(input_img)
    layer_2 = Conv2D(n_filters_conv*2, (5, 5), padding='same', activation='relu')(layer_2)

    # First the Convolution and then the maxpooling
    layer_3 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(input_img)
    layer_3 = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(layer_3)
    # First the maxpooling and then the Convolution.
    # layer_3 = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(input_img)
    # layer_3 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(layer_3)

    mid_1 = concatenate([layer_1, layer_2, layer_3], axis=3)

    # Additional layers
    layer_4 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(mid_1)
    layer_4 = Conv2D(n_filters_conv*2, (3, 3), padding='same', activation='relu')(layer_4)

    layer_5 = Conv2D(n_filters_conv, (1, 1), padding='same', activation='relu')(mid_1)
    layer_5 = Conv2D(n_filters_conv*2, (5, 5), padding='same', activation='relu')(layer_5)

    # First the Convolution and then the maxpooling
    layer_6 = Conv2D(n_filters_conv*2, (1, 1), padding='same', activation='relu')(mid_1)
    layer_6 = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(layer_6)
    # First the maxpooling and then the Convolution.
    # layer_6 = MaxPooling2D((3, 3), strides=(1, 1), padding='same')(mid_1)
    # layer_6 = Conv2D(n_filters_conv*2, (1, 1), padding='same', activation='relu')(layer_6)

    mid_2 = concatenate([layer_4, layer_5, layer_6], axis=3)

    flat_1 = Flatten()(mid_2)

    # Three dense layers as described in SPIE 2024 paper (Section 2.3.2).
    dense = Dense(10*n_filters_dense, activation='relu')(flat_1)
    dense = Dense(5*n_filters_dense, activation='relu')(dense)
    dense = Dense(n_filters_dense, activation='relu')(dense)
    output = Dense(N_orders, activation=final_activation)(dense)

    # dense_1 = Dense(2400, activation='relu')(flat_1)
    # dense_2 = Dense(1200, activation='relu')(dense_1)
    # dense_3 = Dense(600, activation='relu')(dense_2)
    # dense_4 = Dense(150, activation='relu')(dense_3)
    # output = Dense(N_orders, activation='tanh')(dense_4)

    model = Model(inputs=[input_img], outputs=output)
    model._name = 'ZerNet'

    return model