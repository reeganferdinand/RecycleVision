"""
=========================================
Module Name : mobilenet_model.py

Purpose:
Build the RecycleVision MobileNetV2
transfer learning model using ImageNet
pretrained weights.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

import tensorflow as tf


# =========================================
# Configuration
# =========================================

IMAGE_SIZE = (224, 224)

INPUT_SHAPE = (
    IMAGE_SIZE[0],
    IMAGE_SIZE[1],
    3,
)

NUM_CLASSES = 12

DROPOUT_RATE = 0.3

LEARNING_RATE = 0.001


# =========================================
# Build MobileNetV2 Model
# =========================================

def build_mobilenet_model():
    """
    Build a MobileNetV2 transfer learning
    model using ImageNet pretrained weights.

    The MobileNetV2 convolutional backbone
    is frozen during the initial training
    stage.

    The classification head is trained for
    the 12 RecycleVision garbage classes.
    """

    # -------------------------------------
    # Input Layer
    # -------------------------------------

    inputs = tf.keras.Input(
        shape=INPUT_SHAPE,
        name="input_image",
    )

    # -------------------------------------
    # MobileNetV2 Preprocessing
    # -------------------------------------

    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        inputs
    )

    # -------------------------------------
    # Pretrained MobileNetV2 Backbone
    # -------------------------------------

    base_model = (
        tf.keras.applications.MobileNetV2(
            input_shape=INPUT_SHAPE,
            include_top=False,
            weights="imagenet",
        )
    )

    # Freeze pretrained backbone
    base_model.trainable = False

    # training=False keeps BatchNorm layers
    # in inference mode.
    x = base_model(
        x,
        training=False,
    )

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

    # -------------------------------------
    # Complete Model
    # -------------------------------------

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="RecycleVision_MobileNetV2",
    )

    return model


# =========================================
# Compile Model
# =========================================

def compile_model(model):
    """
    Compile the MobileNetV2 transfer
    learning model.
    """

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=(
            tf.keras.losses
            .SparseCategoricalCrossentropy()
        ),
        metrics=[
            tf.keras.metrics
            .SparseCategoricalAccuracy(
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
    Validate model input/output shapes,
    trainable parameters, forward pass,
    and softmax probabilities.
    """

    print("=" * 70)
    print("RECYCLEVISION MOBILENETV2 TRANSFER LEARNING")
    print("=" * 70)

    print("\nMODEL SUMMARY")
    print("-" * 70)

    model.summary()

    # -------------------------------------
    # Parameter Counts
    # -------------------------------------

    total_parameters = model.count_params()

    trainable_parameters = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )

    non_trainable_parameters = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.non_trainable_weights
    )

    # -------------------------------------
    # Dummy Forward Pass
    # -------------------------------------

    dummy_batch = tf.random.uniform(
        shape=(
            2,
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3,
        ),
        minval=0,
        maxval=255,
        dtype=tf.float32,
    )

    predictions = model(
        dummy_batch,
        training=False,
    )

    probability_sums = tf.reduce_sum(
        predictions,
        axis=1,
    )

    # -------------------------------------
    # Validation Checks
    # -------------------------------------

    expected_input_shape = (
        None,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3,
    )

    expected_output_shape = (
        None,
        NUM_CLASSES,
    )

    input_shape_valid = (
        model.input_shape
        == expected_input_shape
    )

    output_shape_valid = (
        model.output_shape
        == expected_output_shape
    )

    forward_pass_valid = (
        predictions.shape
        == (2, NUM_CLASSES)
    )

    softmax_valid = bool(
        tf.reduce_all(
            tf.abs(
                probability_sums - 1.0
            )
            < 1e-5
        ).numpy()
    )

    # -------------------------------------
    # Results
    # -------------------------------------

    print("\n" + "=" * 70)
    print("MOBILENETV2 VALIDATION")
    print("=" * 70)

    print(
        f"Expected Input Shape : "
        f"{expected_input_shape}"
    )

    print(
        f"Actual Input Shape   : "
        f"{model.input_shape}"
    )

    print(
        f"Expected Output Shape: "
        f"{expected_output_shape}"
    )

    print(
        f"Actual Output Shape  : "
        f"{model.output_shape}"
    )

    print()

    print(
        f"Total Parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable Parameters : "
        f"{trainable_parameters:,}"
    )

    print(
        f"Frozen Parameters    : "
        f"{non_trainable_parameters:,}"
    )

    print()

    print(
        f"Dummy Batch Shape    : "
        f"{dummy_batch.shape}"
    )

    print(
        f"Prediction Shape     : "
        f"{predictions.shape}"
    )

    print(
        f"Probability Sums     : "
        f"{probability_sums.numpy()}"
    )

    print()

    print(
        f"Input Shape Valid    : "
        f"{input_shape_valid}"
    )

    print(
        f"Output Shape Valid   : "
        f"{output_shape_valid}"
    )

    print(
        f"Forward Pass Valid   : "
        f"{forward_pass_valid}"
    )

    print(
        f"Softmax Output Valid : "
        f"{softmax_valid}"
    )

    print("\n" + "=" * 70)
    print("MOBILENETV2 VALIDATION COMPLETE")
    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    model = build_mobilenet_model()

    model = compile_model(
        model
    )

    validate_model(
        model
    )


if __name__ == "__main__":
    main()