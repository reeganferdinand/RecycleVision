"""
=========================================
Module Name : custom_cnn.py

Purpose:
Define the baseline Custom CNN model for
RecycleVision garbage image classification.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

import tensorflow as tf

from src.preprocessing.data_augmentation import (
    create_augmentation_pipeline,
)


# =========================================
# Configuration
# =========================================

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
IMAGE_CHANNELS = 3

NUM_CLASSES = 12

DROPOUT_RATE = 0.40


# =========================================
# Build Custom CNN
# =========================================

def build_custom_cnn():
    """
    Build the baseline CNN architecture.

    Input:
        224 x 224 x 3 RGB image

    Output:
        Probability distribution across
        12 garbage classes.
    """

    augmentation = create_augmentation_pipeline()

    inputs = tf.keras.Input(
        shape=(
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            IMAGE_CHANNELS,
        ),
        name="input_image",
    )

    # -------------------------------------
    # Training-only augmentation
    # -------------------------------------

    x = augmentation(inputs)

    # -------------------------------------
    # Normalize 0-255 -> 0-1
    # -------------------------------------

    x = tf.keras.layers.Rescaling(
        1.0 / 255.0,
        name="rescaling",
    )(x)

    # -------------------------------------
    # Convolution Block 1
    # -------------------------------------

    x = tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv_1",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="batch_norm_1"
    )(x)

    x = tf.keras.layers.ReLU(
        name="relu_1"
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2,
        name="max_pool_1",
    )(x)

    # -------------------------------------
    # Convolution Block 2
    # -------------------------------------

    x = tf.keras.layers.Conv2D(
        filters=64,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv_2",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="batch_norm_2"
    )(x)

    x = tf.keras.layers.ReLU(
        name="relu_2"
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2,
        name="max_pool_2",
    )(x)

    # -------------------------------------
    # Convolution Block 3
    # -------------------------------------

    x = tf.keras.layers.Conv2D(
        filters=128,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv_3",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="batch_norm_3"
    )(x)

    x = tf.keras.layers.ReLU(
        name="relu_3"
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2,
        name="max_pool_3",
    )(x)

    # -------------------------------------
    # Convolution Block 4
    # -------------------------------------

    x = tf.keras.layers.Conv2D(
        filters=256,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv_4",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="batch_norm_4"
    )(x)

    x = tf.keras.layers.ReLU(
        name="relu_4"
    )(x)

    # -------------------------------------
    # Classification Head
    # -------------------------------------

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pool"
    )(x)

    x = tf.keras.layers.Dropout(
        DROPOUT_RATE,
        name="dropout",
    )(x)

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="RecycleVision_Custom_CNN",
    )

    return model


# =========================================
# Compile Model
# =========================================

def compile_model(model):
    """
    Compile the baseline CNN.

    SparseCategoricalCrossentropy is used
    because labels are integer encoded
    from 0 to 11.
    """

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
    )

    return model


# =========================================
# Validate Model
# =========================================

def validate_model(model):
    """
    Validate input/output shapes and perform
    a forward pass using dummy images.
    """

    print("\n" + "=" * 70)
    print("CUSTOM CNN VALIDATION")
    print("=" * 70)

    expected_input = (
        None,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        IMAGE_CHANNELS,
    )

    expected_output = (
        None,
        NUM_CLASSES,
    )

    print(
        f"Expected Input Shape : "
        f"{expected_input}"
    )

    print(
        f"Actual Input Shape   : "
        f"{model.input_shape}"
    )

    print(
        f"Expected Output Shape: "
        f"{expected_output}"
    )

    print(
        f"Actual Output Shape  : "
        f"{model.output_shape}"
    )

    if model.input_shape != expected_input:
        raise ValueError(
            "Unexpected model input shape."
        )

    if model.output_shape != expected_output:
        raise ValueError(
            "Unexpected model output shape."
        )

    # Dummy batch: two RGB images
    dummy_images = tf.random.uniform(
        shape=(
            2,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            IMAGE_CHANNELS,
        ),
        minval=0,
        maxval=255,
        dtype=tf.float32,
    )

    # Explicit training=False ensures
    # augmentation is disabled here.
    predictions = model(
        dummy_images,
        training=False,
    )

    print(
        f"\nDummy Batch Shape    : "
        f"{dummy_images.shape}"
    )

    print(
        f"Prediction Shape     : "
        f"{predictions.shape}"
    )

    probability_sums = tf.reduce_sum(
        predictions,
        axis=1,
    )

    print(
        "Probability Sums     : "
        f"{probability_sums.numpy()}"
    )

    if predictions.shape != (
        2,
        NUM_CLASSES,
    ):
        raise ValueError(
            "Forward-pass output shape is invalid."
        )

    if not bool(
        tf.reduce_all(
            tf.abs(
                probability_sums - 1.0
            ) < 1e-5
        ).numpy()
    ):
        raise ValueError(
            "Softmax probabilities do not sum to 1."
        )

    print(
        "\nInput Shape Valid    : True"
    )

    print(
        "Output Shape Valid   : True"
    )

    print(
        "Forward Pass Valid   : True"
    )

    print(
        "Softmax Output Valid : True"
    )

    print("\n" + "=" * 70)
    print("CUSTOM CNN VALIDATION COMPLETE")
    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)
    print("RECYCLEVISION CUSTOM CNN")
    print("=" * 70)

    model = build_custom_cnn()

    model = compile_model(
        model
    )

    print("\nMODEL SUMMARY")
    print("-" * 70)

    model.summary()

    validate_model(
        model
    )


if __name__ == "__main__":
    main()