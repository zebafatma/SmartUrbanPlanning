from tensorflow.keras import Model, layers


def conv_block(x, filters):
    """
    Two consecutive convolution layers with Batch Normalization.
    """

    x = layers.Conv2D(
        filters, kernel_size=3, padding="same", kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters, kernel_size=3, padding="same", kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    return x


def encoder_block(x, filters):
    """
    Encoder Block
    """

    c = conv_block(x, filters)

    p = layers.MaxPooling2D((2, 2))(c)

    return c, p


def decoder_block(x, skip_features, filters):
    """
    Decoder Block with Learnable Upsampling
    """

    x = layers.Conv2DTranspose(filters, kernel_size=2, strides=2, padding="same")(x)

    x = layers.Concatenate()([x, skip_features])

    x = conv_block(x, filters)

    return x


def unet_model(input_shape=(256, 256, 3)):
    """
    Improved U-Net Model
    """

    inputs = layers.Input(input_shape)

    # -------------------------
    # Encoder
    # -------------------------

    s1, p1 = encoder_block(inputs, 32)

    s2, p2 = encoder_block(p1, 64)

    s3, p3 = encoder_block(p2, 128)

    # -------------------------
    # Bottleneck
    # -------------------------

    b = conv_block(p3, 256)

    b = layers.Dropout(0.3)(b)

    # -------------------------
    # Decoder
    # -------------------------

    d1 = decoder_block(b, s3, 128)

    d2 = decoder_block(d1, s2, 64)

    d3 = decoder_block(d2, s1, 32)

    # -------------------------
    # Output
    # -------------------------

    outputs = layers.Conv2D(1, kernel_size=1, activation="sigmoid")(d3)

    model = Model(inputs, outputs, name="Improved_UNet")

    return model
