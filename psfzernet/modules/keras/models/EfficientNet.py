import tensorflow as tf

def get_model(img_size, N_orders,weights='imagenet',which='ResNet50'):
    '''
    which: ResNet50, ResNet50V2, ResNet101, ResNet152
    weights: None, 'imagenet'
    '''

    base_model = getattr(tf.keras.applications,which)(        
        include_top=False,
        weights=None,
        # input_tensor=None,
        input_shape=(img_size,img_size,3),
        # pooling=None,
        classes=N_orders,
        classifier_activation="tanh",
    )

    if weights=='imagenet':
        for layer in base_model.layers:
            layer.trainable = False
    else : 
        for layer in base_model.layers:
            layer.trainable = True

    # print('base_model.layers : ',len(base_model.layers))

    # for layer in base_model.layers[:20]:
    #     layer.trainable = True
    # for layer in base_model.layers[-10:]:
    #     layer.trainable = True

    for layer in base_model.layers[:]:
        layer.trainable = True

    from keras import backend as K
    from keras.layers import Input, Conv2D , Dense, Flatten ; from keras.models import Model

    input_tensor = Input(shape=(img_size,img_size,1) )
    x = Conv2D(3,(3,3),padding='same')(input_tensor)    # x has a dimension of (IMG_SIZE,IMG_SIZE,3)

    out = base_model(x) 
    flat = Flatten()(out)
    dense = Dense(N_orders,activation='tanh')(flat)

    model = Model(inputs=input_tensor,outputs=dense,name=base_model.name)
    
    model._name = which
    return model

