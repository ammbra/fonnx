package com.example.onnx.fer.infrastructure.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SoftmaxProbabilityNormalizerTest {

    private static final float EPSILON = 1e-6f;

    @Test
    void normalizeShouldReturnProbabilitiesSummingToOne() {
        var normalizer = new SoftmaxProbabilityNormalizer();

        float[] normalized = normalizer.normalize(new float[]{1.0f, 2.0f, 3.0f});

        float sum = 0.0f;
        for (float value : normalized) {
            sum += value;
        }

        assertEquals(1.0f, sum, EPSILON);
    }

    @Test
    void normalizeShouldPreserveOrderingFromRawScores() {
        var normalizer = new SoftmaxProbabilityNormalizer();

        float[] normalized = normalizer.normalize(new float[]{-1.0f, 0.0f, 5.0f});

        assertTrue(normalized[2] > normalized[1]);
        assertTrue(normalized[1] > normalized[0]);
    }

    @Test
    void normalizeShouldHandleEqualScoresAsUniformDistribution() {
        var normalizer = new SoftmaxProbabilityNormalizer();

        float[] normalized = normalizer.normalize(new float[]{4.0f, 4.0f, 4.0f, 4.0f});

        for (float value : normalized) {
            assertEquals(0.25f, value, EPSILON);
        }
    }
}