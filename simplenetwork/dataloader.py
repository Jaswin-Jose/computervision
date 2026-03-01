from imgloader import parse_csvline
import tensorflow as tf

# Define datasets
train_dataset = (
    tf.data.TextLineDataset("flower_photos/train.csv").skip(1)
    .map(parse_csvline, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(16)
    .prefetch(tf.data.AUTOTUNE)
  )

test_dataset = (
    tf.data.TextLineDataset("flower_photos/test.csv").skip(1)
    .map(parse_csvline, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(16)
    .prefetch(tf.data.AUTOTUNE)
)
