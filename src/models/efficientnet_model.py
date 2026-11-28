"""
============================================================
Module Name : efficientnet_model.py

Purpose:
Build and validate the EfficientNetB0 transfer-learning model
for the RecycleVision waste classification project.

Architecture:
    Input Image
        ↓
    EfficientNetB0 Pretrained Backbone
        ↓
    Global Average Pooling
        ↓
    Dropout
        ↓
    Dense Softmax Classification Layer

The EfficientNetB0 backbone is initially frozen.
============================================================
"""

import os

# Reduce TensorFlow console noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import keras
from keras import layers


# ============================================================
# Configuration
# ============================================================

IMAGE_SIZE = (224, 224)

NUM_CLASSES = 12

DROPOUT_RATE = 0.30

MODEL_NAME = "RecycleVision_EfficientNetB0"


# ============================================================
# Build EfficientNetB0 Model
# ============================================================

def build_efficientnet_model(
    num_classes=NUM_CLASSES,
    image_size=IMAGE_SIZE,
    dropout_rate=DROPOUT_RATE,
):
    """
    Build an EfficientNetB0 transfer-learning model.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    image_size : tuple
        Input image dimensions.

    dropout_rate : float
        Dropout probability before the final classification layer.

    Returns
    -------
    model : tf.keras.Model
        Compiled EfficientNetB0 transfer-learning model.
    """

    input_shape = (
        image_size[0],
        image_size[1],
        3,
    )

    # --------------------------------------------------------
    # Input Layer
    # --------------------------------------------------------

    inputs = keras.Input(
        shape=input_shape,
        name="input_image",
    )

    # --------------------------------------------------------
    # EfficientNetB0 Backbone
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # EfficientNetB0 in modern Keras already contains its own
    # input rescaling / normalization layer.
    #
    # Therefore we feed the dataset's 0-255 pixel values
    # directly into the backbone.
    # --------------------------------------------------------

    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )

    # Freeze pretrained backbone for initial transfer learning
    backbone.trainable = False

    # --------------------------------------------------------
    # Feature Extraction
    # --------------------------------------------------------

    x = backbone(
        inputs,
        training=False,
    )

    # --------------------------------------------------------
    # Global Average Pooling
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D(
        name="global_average_pool"
    )(x)

    # --------------------------------------------------------
    # Dropout
    # --------------------------------------------------------

    x = layers.Dropout(
        dropout_rate,
        name="dropout"
    )(x)

    # --------------------------------------------------------
    # Classification Layer
    # --------------------------------------------------------

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions",
    )(x)

    # --------------------------------------------------------
    # Final Model
    # --------------------------------------------------------

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=MODEL_NAME,
    )

    return model


# ============================================================
# Compile Model
# ============================================================

def compile_efficientnet_model(
    model,
    learning_rate=0.001,
):
    """
    Compile EfficientNetB0 for multi-class classification.
    """

    optimizer = keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# Model Validation
# ============================================================

def validate_efficientnet_model(model):
    """
    Validate EfficientNetB0 architecture using a dummy batch.
    """

    print("\n" + "=" * 70)
    print("EFFICIENTNETB0 VALIDATION")
    print("=" * 70)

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

    actual_input_shape = model.input_shape
    actual_output_shape = model.output_shape

    print(
        f"Expected Input Shape : {expected_input_shape}"
    )

    print(
        f"Actual Input Shape   : {actual_input_shape}"
    )

    print(
        f"Expected Output Shape: {expected_output_shape}"
    )

    print(
        f"Actual Output Shape  : {actual_output_shape}"
    )

    # --------------------------------------------------------
    # Parameter Counts
    # --------------------------------------------------------

    total_parameters = model.count_params()

    trainable_parameters = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )

    frozen_parameters = (
        total_parameters - trainable_parameters
    )

    print()

    print(
        f"Total Parameters     : {total_parameters:,}"
    )

    print(
        f"Trainable Parameters : {trainable_parameters:,}"
    )

    print(
        f"Frozen Parameters    : {frozen_parameters:,}"
    )

    # --------------------------------------------------------
    # Dummy Forward Pass
    # --------------------------------------------------------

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

    print()

    print(
        f"Dummy Batch Shape    : {dummy_batch.shape}"
    )

    print(
        f"Prediction Shape     : {predictions.shape}"
    )

    print(
        f"Probability Sums     : "
        f"{probability_sums.numpy()}"
    )

    # --------------------------------------------------------
    # Validation Checks
    # --------------------------------------------------------

    input_shape_valid = (
        actual_input_shape == expected_input_shape
    )

    output_shape_valid = (
        actual_output_shape == expected_output_shape
    )

    forward_pass_valid = (
        predictions.shape == (2, NUM_CLASSES)
    )

    softmax_output_valid = bool(
        tf.reduce_all(
            tf.abs(probability_sums - 1.0)
            < 1e-5
        ).numpy()
    )

    print()

    print(
        f"Input Shape Valid    : {input_shape_valid}"
    )

    print(
        f"Output Shape Valid   : {output_shape_valid}"
    )

    print(
        f"Forward Pass Valid   : {forward_pass_valid}"
    )

    print(
        f"Softmax Output Valid : {softmax_output_valid}"
    )

    # --------------------------------------------------------
    # Backbone Information
    # --------------------------------------------------------

    backbone = None

    for layer in model.layers:
        if "efficientnet" in layer.name.lower():
            backbone = layer
            break

    print()

    if backbone is not None:

        print(
            f"Backbone Name        : {backbone.name}"
        )

        print(
            f"Backbone Trainable   : {backbone.trainable}"
        )

        print(
            f"Backbone Layers      : {len(backbone.layers)}"
        )

    # --------------------------------------------------------
    # Final Validation
    # --------------------------------------------------------

    all_valid = all(
        [
            input_shape_valid,
            output_shape_valid,
            forward_pass_valid,
            softmax_output_valid,
        ]
    )

    print()

    if all_valid:

        print(
            "Model Architecture   : VALID"
        )

    else:

        print(
            "Model Architecture   : INVALID"
        )

    print("=" * 70)
    print("EFFICIENTNETB0 VALIDATION COMPLETE")
    print("=" * 70)

    return all_valid


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("RECYCLEVISION EFFICIENTNETB0 TRANSFER LEARNING")
    print("=" * 70)

    # --------------------------------------------------------
    # Build Model
    # --------------------------------------------------------

    model = build_efficientnet_model()

    # --------------------------------------------------------
    # Compile Model
    # --------------------------------------------------------

    model = compile_efficientnet_model(
        model,
        learning_rate=0.001,
    )

    # --------------------------------------------------------
    # Model Summary
    # --------------------------------------------------------

    print("\nMODEL SUMMARY")
    print("-" * 70)

    model.summary()

    # --------------------------------------------------------
    # Validate Architecture
    # --------------------------------------------------------

    validation_result = (
        validate_efficientnet_model(model)
    )

    if not validation_result:

        raise RuntimeError(
            "EfficientNetB0 model validation failed."
        )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()