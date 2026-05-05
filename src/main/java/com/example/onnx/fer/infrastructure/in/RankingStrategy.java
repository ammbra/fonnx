package com.example.onnx.fer.infrastructure.in;

public interface RankingStrategy {

    int[] top(float[] values, int limit);
}
