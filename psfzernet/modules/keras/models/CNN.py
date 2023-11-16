
from keras import models
from keras import layers
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense

def get_model(img_size, output_classes,n_filters=256):
    '''
    Optimized for low resolution images such as 32x32
    '''
    input_shape = (img_size, img_size, 1)
    inputs = Input(shape=input_shape)

    x = Conv2D(n_filters, (1, 1), activation='relu')(inputs)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(n_filters*2, (3, 3), activation='relu')(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(n_filters*4, (3, 3), activation='relu')(x)
    x = MaxPooling2D((2, 2))(x)

    x = Flatten()(x)
    x = Dense(n_filters*2, activation='relu')(x)
    x = Dense(64, activation='relu')(x)
    outputs = Dense(output_classes, activation='tanh')(x)

    model = Model(inputs=inputs, outputs=outputs)
    model._name = 'CNN'
    return model