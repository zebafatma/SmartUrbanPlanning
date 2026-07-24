from tensorflow.keras import layers, models

def unet_model():
    inputs = layers.Input((256,256,3))

    c1 = layers.Conv2D(32,3,activation='relu',padding='same')(inputs)
    p1 = layers.MaxPooling2D()(c1)

    c2 = layers.Conv2D(64,3,activation='relu',padding='same')(p1)
    p2 = layers.MaxPooling2D()(c2)

    b = layers.Conv2D(128,3,activation='relu',padding='same')(p2)

    u1 = layers.UpSampling2D()(b)
    c3 = layers.Conv2D(32,3,activation='relu',padding='same')(u1)

    u2 = layers.UpSampling2D()(c3)
    c4 = layers.Conv2D(16,3,activation='relu',padding='same')(u2)

    outputs = layers.Conv2D(1,1,activation='sigmoid')(c4)

    model = models.Model(inputs, outputs)
    return model