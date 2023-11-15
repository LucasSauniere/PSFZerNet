from keras.models import Model, Sequential
from keras.layers import Conv2D, MaxPooling2D, Dropout, UpSampling2D, concatenate , Dense , Input
import math

def get_unet(img_size ,nodes=64):
    input_shape = (img_size,img_size,1)
    inputs = Input(shape=input_shape,name='Input')
    size_unet = 4
    power_nodes = int(math.log(nodes,2)) # nodes must be a power of 2
    def unet(input):
        # print('\nCustom Unet : ')
        layers = []
        index = 1
        for i in range(size_unet+1):
            conv = Conv2D(2**(i+power_nodes), 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_1')(input)
            conv = Conv2D(2**(i+power_nodes), 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_2')(conv)
            if i>2:
                conv = Dropout(0.5,name = 'Drop'+str(index))(conv)
            if i!=size_unet:
                layers.append(conv)
            if i<size_unet:
                conv = MaxPooling2D(pool_size=(2, 2),name='Pool'+str(i+1))(conv)
            input = conv
            index += 1
        # print([i.shape for i in layers])

        for i in range(size_unet)[::-1]:
            up = Conv2D(2**(i+power_nodes), 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal',name='UpConv'+str(i+1))(UpSampling2D(size = (2,2))(input))
            # print('layers : ',layers[i].shape,'couche : ',i,'up : ',up.shape)
            merge = concatenate([layers[i],up], axis = 3)
            conv = Conv2D(2**(i+power_nodes), 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_1')(merge)
            conv = Conv2D(2**(i+power_nodes), 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_2')(conv)
            if i ==0 : 
                conv = Conv2D(2, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_3')(conv)
                conv = Conv2D(1, 1, activation = 'softmax', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_4')(conv)
                conv = Conv2D(1, 1, activation = 'sigmoid', padding = 'same', kernel_initializer = 'he_normal',name='Conv'+str(index)+'_5')(conv)
            input = conv
            index += 1
        return input

    def iterative_unet(input):
        # print('Real Unet : ')
        conv1 = Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(input)
        conv1 = Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv1)
        pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

        conv2 = Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool1)
        conv2 = Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv2)
        pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

        conv3 = Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool2)
        conv3 = Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv3)
        pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

        conv4 = Conv2D(512, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool3)
        conv4 = Conv2D(512, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv4)
        drop4 = Dropout(0.5)(conv4)
        pool4 = MaxPooling2D(pool_size=(2, 2))(drop4)

        conv5 = Conv2D(1024, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool4)
        conv5 = Conv2D(1024, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv5)
        drop5 = Dropout(0.5)(conv5)
        # encoded = drop5
        # layers = [conv1,conv2,conv3,drop4]
        # print([i.shape for i in layers])
    
        up6 = Conv2D(512, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(UpSampling2D(size = (2,2))(drop5))
        # print('layers : ',layers[3].shape,'couche : ',3,'up : ',up6.shape)
        merge6 = concatenate([drop4,up6], axis = 3)
        conv6 = Conv2D(512, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge6)
        conv6 = Conv2D(512, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv6)

        up7 = Conv2D(256, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(UpSampling2D(size = (2,2))(conv6))
        merge7 = concatenate([conv3,up7], axis = 3)
        conv7 = Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge7)
        conv7 = Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv7)

        up8 = Conv2D(128, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(UpSampling2D(size = (2,2))(conv7))
        merge8 = concatenate([conv2,up8], axis = 3)
        conv8 = Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge8)
        conv8 = Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv8)

        up9 = Conv2D(64, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(UpSampling2D(size = (2,2))(conv8))
        merge9 = concatenate([conv1,up9], axis = 3)
        conv9 = Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge9)
        conv9 = Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv9)

        conv9 = Conv2D(2, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv9)
        # conv10 = Conv2D(1, 1, activation = 'softmax')(conv9)
        conv10 = Conv2D(1, 1, activation = 'sigmoid')(conv9)
        decoded = conv10

        return decoded
    
    unet_inputs = inputs

    # decoded = iterative_unet(unet_inputs)
    decoded = unet(unet_inputs)

    unet_outputs = decoded
    unet = Model(unet_inputs, unet_outputs, name='unet')
    # model.compile(optimizer = Adam(lr = 1e-4), loss = 'binary_crossentropy', metrics = ['accuracy'])

    return unet

def get_classifier(num_classes,latent_dim):
    classifier = Sequential()
    classifier.add(Dense(256, activation='relu', input_dim=latent_dim))
    classifier.add(Dropout(0.2))
    classifier.add(Dense(num_classes, activation='softmax'))
    # classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return classifier

def get_combined(img_size , num_classes,latent_dim ):
    # create unet model
    unet = get_unet(img_size)

    # create classifier model
    classifier = get_classifier(num_classes,latent_dim)

    # create classifier model
    classifier_inputs = Input(shape=unet.outputs.shape[1:])
    classifier_outputs = classifier(classifier_inputs)

    # combine the two models
    combined_outputs = classifier_outputs(unet.outputs)
    combined_model = Model(inputs=unet.inputs, outputs=combined_outputs)

    # compile the combined model
    # combined_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    return combined_model