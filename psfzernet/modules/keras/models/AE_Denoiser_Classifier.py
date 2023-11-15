
from keras import Model , Input
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, concatenate
from keras import layers

def get_autoencoder(img_size,latent_dim):
    # Encoder
    inputs_img    = Input(shape=(img_size, img_size, 1))
    x         = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(inputs_img)
    x         = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
    x         = layers.Flatten()(x)
    x         = layers.Dense(16, activation="relu")(x)
    encoded         = layers.Dense(latent_dim)(x)
    encoder = Model(inputs_img, encoded, name="encoder")

    # Decoder
    inputs_enc  = Input(shape=(latent_dim,))
    x       = layers.Dense(8 * 8 * 64, activation="relu")(inputs_enc)
    x       = layers.Reshape((8, 8, 64))(x)
    x       = layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)
    x       = layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)
    outputs = layers.Conv2DTranspose(1, 3, activation="sigmoid", padding="same")(x)
    decoder = Model(inputs_enc, outputs, name="decoder")

    # Autoencoder denoiser
    latents   = encoder(inputs_img)
    outputs   = decoder(latents)
    ae = Model(inputs_img,outputs, name='ae')

    return ae, encoder, decoder

def get_cnn1(img_size):
    inputs_img    = Input(shape=(img_size, img_size, 1))
    # First CNN
    x         = layers.Conv2D(32, (1,1),  activation='relu')(inputs_img)
    x         = layers.MaxPooling2D((2,2))(x)
    x         = layers.Dropout(0.2)(x)

    x         = layers.Conv2D(64, (3,3), activation='relu')(x)
    x         = layers.MaxPooling2D((2,2))(x)
    x         = layers.Dropout(0.2)(x)

    x         = layers.Conv2D(128,(3,3), activation='relu')(x) 
    x         = layers.Flatten()(x)
    x         = layers.Dense(512, activation='relu')(x)
    x         = layers.Dense(100, activation='relu')(x)
    outputs   = layers.Dropout(0.5)(x)

    cnn1       = Model(inputs_img, outputs, name='cnn1')
    return cnn1 


def get_cnn2(img_size):
    inputs_img    = Input(shape=(img_size, img_size, 1))
    # Second CNN
    x         = layers.Conv2D(32, (5,5),  activation='relu')(inputs_img)
    x         = layers.MaxPooling2D((2,2))(x)
    x         = layers.Dropout(0.3)(x)

    x         = layers.Conv2D(64, (5,5), activation='relu')(x)
    x         = layers.MaxPooling2D((2,2))(x)
    x         = layers.Dropout(0.3)(x)

    x         = layers.Conv2D(128,(3,3), activation='relu')(x) 
    x         = layers.Flatten()(x)
    x         = layers.Dense(512, activation='relu')(x)
    x         = layers.Dense(50, activation='relu')(x)
    outputs   = layers.Dropout(0.3)(x)

    cnn2       = Model(inputs_img, outputs, name='cnn2')
    return cnn2

def get_ae_denoiser_classifier(img_size, latent_dim, N_orders):
    '''
    Returns a model uses denoising and classifying at the same time.
    The predict function of this model will return the denoised images and the predicted classes
    For now, it only works with 32*32 images, because I don't know how to make the autoencoder respect the input shape == output shape
    '''
    ae, encoder, decoder = get_autoencoder(img_size, latent_dim)
    inputs_img    = Input(shape=(img_size, img_size, 1))
    # Use the autoencoder to denoise the images
    denoised = ae(inputs_img)

    # Use the two CNNs to classify the images
    cnn1 = get_cnn1(img_size)
    branch_1 = cnn1(inputs_img)
    cnn2 = get_cnn2(img_size)
    branch_2 = cnn2(inputs_img)
    x        = layers.concatenate([branch_1,branch_2], axis=1)
    classcat = layers.Dense(N_orders, activation='tanh', name='cnn')(x)
    # classcat = layers.Dense(N_orders, activation='softmax', name='cnn')(x)

    model = Model(inputs_img, [denoised, classcat])

    # model.compile(optimizer='rmsprop', 
    #             loss={'ae':'binary_crossentropy', 'cnn':'sparse_categorical_crossentropy'},
    #             loss_weights=[1,1],
    #             metrics={'cnn':'accuracy'} )
    
    return model

# Path: modules/models/AE_Denoiser_Classifier.py

