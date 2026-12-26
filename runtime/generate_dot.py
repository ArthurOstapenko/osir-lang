"""Regenera dot.mlmodel con coremltools 9.0. No se necesita al compilar OSIR."""
from pathlib import Path

from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.proto.FeatureTypes_pb2 import ArrayFeatureType

builder = NeuralNetworkBuilder(
    [("db", datatypes.Array(1, 1, 2048, 128)), ("q", datatypes.Array(1, 1, 1, 128))],
    [("scores", datatypes.Array(1, 1, 2048, 1))],
    disable_rank5_shape_mapping=True,
)
builder.add_multiply_broadcastable("product", ["db", "q"], "p")
builder.add_reduce_sum("sum", "p", "scores", axes=[3], keepdims=True)
spec = builder.spec
for feature in [*spec.description.input, *spec.description.output]:
    feature.type.multiArrayType.dataType = ArrayFeatureType.FLOAT32
Path(__file__).with_name("dot.mlmodel").write_bytes(spec.SerializeToString())
