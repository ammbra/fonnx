package com.example.onnx.fer.infrastructure.math;

import com.example.onnx.fer.infrastructure.in.ProbabilityNormalizer;

public class SoftmaxProbabilityNormalizer implements ProbabilityNormalizer {

    @Override
    public float[] normalize(float[] scores) {
        float max = Float.NEGATIVE_INFINITY;
        for (float score : scores) {
            if (score > max) {
                max = score;
            }
        }

        double sum = 0.0;
        double[] exps = new double[scores.length];
        for (int index = 0; index < scores.length; index++) {
            exps[index] = Math.exp(scores[index] - max);
            sum += exps[index];
        }

        float[] normalized = new float[scores.length];
        for (int index = 0; index < scores.length; index++) {
            normalized[index] = (float) (exps[index] / sum);
        }
        return normalized;
    }
}
