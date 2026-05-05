package com.example.onnx.fer.infrastructure.in;

public interface ProbabilityNormalizer {

    float[] normalize(float[] scores);
}
