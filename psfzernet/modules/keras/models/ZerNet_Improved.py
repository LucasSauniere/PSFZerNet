from keras import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, concatenate, BatchNormalization, Activation, Dropout

def ConvBlock(input_tensor, num_filters=16, kernel_size=(3, 3), activation='relu', name='ConvBlock', pooling=False):
    if not pooling:
        # 1x1 conv
        layer = Conv2D(num_filters, (1, 1), padding='same', activation=activation, name=name+'_1x1_conv_1')(input_tensor)
    else : 
        layer = MaxPooling2D(pool_size=kernel_size, strides=(1,1), padding='same', name=name+'_maxpool_1')(input_tensor)
    # nxn conv, with twice num of filters
    layer = Conv2D(2*num_filters, kernel_size, padding='same', activation=activation, name=name+'_3x3_conv_1')(layer)
    return layer


def InceptionBlock(input_tensor, num_filters=16, activation='relu', name='InceptionBlock'):
    layer1 = ConvBlock(input_tensor, num_filters=num_filters, kernel_size=(3,3), activation=activation, name=name+'_ConvBlock_1', pooling=False)
    layer2 = ConvBlock(input_tensor, num_filters=num_filters, kernel_size=(5,5), activation=activation, name=name+'_ConvBlock_2', pooling=False)
    layer3 = ConvBlock(input_tensor, num_filters=num_filters, kernel_size=(3,3), activation=activation, name=name+'_ConvBlock_3', pooling=True)
    mid = concatenate([layer1, layer2, layer3], axis=3, name=name+'_Concatenate_1')
    return mid 

def DenseBlock(input_tensor, num_filters=256, 
               activation='relu', name='DenseBlock', dropout_rate=0.25, 
               final_activation='relu',output_size=None):
    dense = Dense(num_filters, activation=activation, name='Dense_1')(input_tensor)
    # dense = Dense(64, activation=activation, name='Dense_2')(dense)
    dense = Dropout(dropout_rate, name='Dropout')(dense)
    output = Dense(output_size, activation=final_activation, name='Output')(dense)
    return output


def get_model(img_size, N_orders, final_activation='tanh', dropout_rate=0.25):
    input_img = Input(shape=(img_size, img_size, 1), name='Input_Image')

    block = InceptionBlock(input_img, num_filters=16, activation='relu', name='InceptionBlock_1')
    block = InceptionBlock(block, num_filters=16, activation='relu', name='InceptionBlock_2')
    block = InceptionBlock(block, num_filters=16, activation='relu', name='InceptionBlock_3')

    flat = Flatten(name='Flatten')(block)
    # flat = Dropout(dropout_rate, name='Dropout')(flat)

    output = DenseBlock(flat, num_filters=256, 
               activation='relu', name='DenseBlock', dropout_rate=dropout_rate, 
               final_activation=final_activation,output_size=N_orders)

    model = Model(inputs=[input_img], outputs=output, name='Improved_ZerNet')

    return model


# def ConvBlock(input_tensor, num_filters=32, kernel_size=(3, 3), activation='relu', name='ConvBlock', pooling=False):
#     layer = Conv2D(num_filters, (1, 1), padding='same', activation=activation, name=name+'_1x1_conv_1')(input_tensor)
#     if not pooling : 
#         # 1x1 conv
#         layer = Conv2D(num_filters, kernel_size, padding='same', activation=activation, name=name+'_1x1_conv_2')(layer)
#     else :
#         layer = MaxPooling2D(pool_size=(3, 3), strides=(1,1), padding='same', name=name+'_maxpool_1')(layer)
#     return layer 