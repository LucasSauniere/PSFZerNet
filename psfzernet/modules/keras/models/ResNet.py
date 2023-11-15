from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization, Activation, Add , ZeroPadding2D , AveragePooling2D

def identity_block(X, f, filters, stage, block):
    """
    Implementation of the identity block as defined in the ResNet paper.
    """
    
    # Naming convention for layers
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'
    
    F1, F2, F3 = filters
    
    X_shortcut = X
    
    # First component of main path
    X = Conv2D(filters=F1, kernel_size=(1, 1), strides=(1, 1), padding='valid', name=conv_name_base + '2a')(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2a')(X)
    X = Activation('relu')(X)
    
    # Second component of main path
    X = Conv2D(filters=F2, kernel_size=(f, f), strides=(1, 1), padding='same', name=conv_name_base + '2b')(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2b')(X)
    X = Activation('relu')(X)

    # Third component of main path
    X = Conv2D(filters=F3, kernel_size=(1, 1), strides=(1, 1), padding='valid', name=conv_name_base + '2c')(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2c')(X)

    # Final step: Add shortcut value to main path, and pass it through a RELU activation
    X = Add()([X_shortcut, X])
    X = Activation('relu')(X)
    
    return X

def convolutional_block(X, f, filters, stage, block, s=2):
    """
    Implementation of the convolutional block as defined in the ResNet paper.
    """
    
    # Naming convention for layers
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'
    
    F1, F2, F3 = filters
    
    X_shortcut = X

    # First component of main path
    X = Conv2D(F1, (1, 1), strides=(s,s), name=conv_name_base + '2a', padding='valid')(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2a')(X)
    X = Activation('relu')(X)

    # Second component of main path
    X = Conv2D(F2, (f, f), strides=(1, 1), name=conv_name_base + '2b', padding='same')(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2b')(X)
    X = Activation('relu')(X)

    # Third component of main path
    X = Conv2D(F3, (1, 1), strides=(1, 1), name=conv_name_base + '2c', padding='valid')(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2c')(X)

    # Shortcut path
    X_shortcut = Conv2D(F3, (1, 1), strides=(s,s), name=conv_name_base+ '1', padding='valid')(X_shortcut)
    X_shortcut = BatchNormalization(axis=3, name=bn_name_base + '1')(X_shortcut)

    # Final step: Add shortcut value to main path, and pass it through a RELU activation
    X = Add()([X_shortcut, X])
    X = Activation('relu')(X)

    return X


def ResNet32(img_size, n_classes,final_activation='tanh'):
    """
    Implementation of the ResNet-32 architecture.
    """
    # Define the input as a tensor with shape input_shape
    input_shape = (img_size,img_size,1)
    X_input = Input(input_shape)

    # Zero-padding
    X = ZeroPadding2D((3, 3))(X_input)

    # Stage 1
    X = Conv2D(16, (3, 3), strides=(1, 1), name='conv1', padding='same')(X)
    X = BatchNormalization(axis=3, name='bn_conv1')(X)
    X = Activation('relu')(X)

    # Stage 2
    for block_name in ['a', 'b', 'c']:
        X = convolutional_block(X, f=3, filters=[16, 16, 64], stage=2, block=block_name, s=1) if block_name == 'a' else identity_block(X, 3, [16, 16, 64], stage=2, block=block_name)
    # X = convolutional_block(X, f=3, filters=[16, 16, 64], stage=2, block='a', s=1)
    # X = identity_block(X, 3, [16, 16, 64], stage=2, block='b')
    # X = identity_block(X, 3, [16, 16, 64], stage=2, block='c')

    # Stage 3
    for block_name in ['a', 'b', 'c', 'd']:
        X = convolutional_block(X, f=3, filters=[32, 32, 128], stage=3, block='a', s=2) if block_name == 'a' else identity_block(X, 3, [32, 32, 128], stage=3, block=block_name)
    # X = convolutional_block(X, f=3, filters=[32, 32, 128], stage=3, block='a', s=2)
    # X = identity_block(X, 3, [32, 32, 128], stage=3, block='b')
    # X = identity_block(X, 3, [32, 32, 128], stage=3, block='c')
    # X = identity_block(X, 3, [32, 32, 128], stage=3, block='d')

    # Stage 4
    for block_name in ['b', 'c', 'd', 'e', 'f']:
        X = convolutional_block(X, f=3, filters=[64, 64, 256], stage=4, block='a', s=2) if block_name == 'a' else identity_block(X, 3, [64, 64, 256], stage=4, block=block_name)
    # X = convolutional_block(X, f=3, filters=[64, 64, 256], stage=4, block='a', s=2)
    # X = identity_block(X, 3, [64, 64, 256], stage=4, block='b')
    # X = identity_block(X, 3, [64, 64, 256], stage=4, block='c')
    # X = identity_block(X, 3, [64, 64, 256], stage=4, block='d')
    # X = identity_block(X, 3, [64, 64, 256], stage=4, block='e')
    # X = identity_block(X, 3, [64, 64, 256], stage=4, block='f')

    # Stage 5
    for block_name in ['a', 'b', 'c']:
        X = convolutional_block(X, f=3, filters=[128, 128, 512], stage=5, block=block_name, s=2) if block_name == 'a' else identity_block(X, 3, [128, 128, 512], stage=5, block=block_name)
    # X = convolutional_block(X, f=3, filters=[128, 128, 512], stage=5, block='a', s=2)
    # X = identity_block(X, 3, [128, 128, 512], stage=5, block='b')
    # X = identity_block(X, 3, [128, 128, 512], stage=5, block='c')

    # AVGPOOL
    X = AveragePooling2D(pool_size=(2,2))(X)

    # Output layer
    X = Flatten()(X)
    X = Dense(n_classes, activation=final_activation, name='fc' + str(n_classes))(X)

    # Create model
    model = Model(inputs=X_input, outputs=X, name='ResNet32')

    return model

