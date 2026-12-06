"""openvla-oft's center crop (issue #1807): experiments/robot/openvla_utils.py `center_crop_image` (crop_scale 0.9, tf.image.crop_and_resize
to 224 x 224, bilinear) on 224 x 224 RGB images, written as PNG. Needs tensorflow (on fedora-ws: ~/venvs/tfcrop, tensorflow-cpu + pillow).

Usage: python oft_center_crop.py <image> <out.png> [<image> <out.png> ...]
"""
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

OPENVLA_IMAGE_SIZE = 224


def crop_and_resize(image, crop_scale, batch_size):
    image = tf.expand_dims(image, axis=0)
    new_heights = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    new_widths = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    boxes = tf.stack([height_offsets, width_offsets, height_offsets + new_heights, width_offsets + new_widths], axis=1)
    image = tf.image.crop_and_resize(image, boxes, tf.range(batch_size), (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE))
    return image[0]


def center_crop_image(image):
    image = tf.convert_to_tensor(np.array(image))
    orig_dtype = image.dtype
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = crop_and_resize(image, 0.9, 1)
    image = tf.clip_by_value(image, 0, 1)
    image = tf.image.convert_image_dtype(image, orig_dtype, saturate=True)
    return Image.fromarray(image.numpy()).convert("RGB")


args = sys.argv[1:]
for src, dst in zip(args[0::2], args[1::2]):
    image = Image.open(src).convert("RGB")
    assert image.size == (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE), f"{src}: {image.size} (the policy's images are 224 x 224)"
    center_crop_image(image).save(dst)
    print("wrote", dst)
