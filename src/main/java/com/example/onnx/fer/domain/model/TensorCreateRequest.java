package com.example.onnx.fer.domain.model;

import com.example.onnx.Tensor;

public record TensorCreateRequest(long[] shape, float[] values, Tensor.ElementType elementType) {
}
