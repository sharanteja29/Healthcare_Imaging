from tensorflow.keras.layers import Layer
import tensorflow as tf

class EncoderBlock(Layer):
    def __init__(self, *args, **kwargs):
        super(EncoderBlock, self).__init__()

    def call(self, inputs):
        return inputs  # dummy pass-through
