from keras.models import Model, Sequential
from keras.layers import Conv2D, MaxPooling2D, Dropout, UpSampling2D, concatenate , Dense , Input, Conv2DTranspose,Flatten,Reshape
import tensorflow as tf
import math

def get_model(img_size ,nb_filters=[32,64,128,256,512]):
    input_shape = (img_size,img_size,1)
    inputs = Input(shape=input_shape,name='Input')
    IMG_CHANNELS = 1
    inputs = Input((img_size, img_size, IMG_CHANNELS))
    s = inputs

    # Level 1
    c1 = Conv2D(8, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(s)
    c1 = Conv2D(8, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    # Level 2
    c2 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p1)
    c2 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    # Level 3 (Bridge)
    c3 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p2)
    c3 = Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c3)

    # Level 2'
    u2 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(c3)
    u2 = concatenate([u2, c2])
    c2_2 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u2)
    c2_2 = Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2_2)

    # Level 1'
    u1 = Conv2DTranspose(8, (2, 2), strides=(2, 2), padding='same')(c2_2)
    u1 = concatenate([u1, c1])
    c1_2 = Conv2D(8, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u1)
    c1_2 = Conv2D(8, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1_2)

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c1_2)

    flat = Flatten()(outputs)

    outputs = Dense(2048, activation='relu', name='latent_space')(flat)
    outputs = Dense(1024, activation='softmax', name='latent_space_2')(outputs)
    outputs = Reshape((32,32,1))(outputs)

    model = Model(inputs=[inputs], outputs=[outputs],name='UnetPP_small')

    return model 

# def get_classifier(num_classes,latent_dim):
#     classifier = Sequential()
#     classifier.add(Dense(256, activation='relu', input_dim=latent_dim))
#     classifier.add(Dropout(0.2))
#     classifier.add(Dense(num_classes, activation='softmax'))
#     # classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return classifier

# def get_combined(img_size , num_classes,latent_dim ):
#     # create unet model
#     unet = get_unet(img_size)

#     # create classifier model
#     classifier = get_classifier(num_classes,latent_dim)

#     # create classifier model
#     classifier_inputs = Input(shape=unet.outputs.shape[1:])
#     classifier_outputs = classifier(classifier_inputs)

#     # combine the two models
#     combined_outputs = classifier_outputs(unet.outputs)
#     combined_model = Model(inputs=unet.inputs, outputs=combined_outputs)

#     # compile the combined model
#     # combined_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#     return combined_model