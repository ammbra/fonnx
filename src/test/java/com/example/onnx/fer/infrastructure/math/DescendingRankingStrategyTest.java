package com.example.onnx.fer.infrastructure.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class DescendingRankingStrategyTest {

    @Test
    void topShouldReturnIndexesSortedByDescendingValue() {
        var strategy = new DescendingRankingStrategy();

        int[] indexes = strategy.top(new float[]{0.2f, 0.9f, 0.5f}, 3);

        assertArrayEquals(new int[]{1, 2, 0}, indexes);
    }

    @Test
    void topShouldRespectLimit() {
        var strategy = new DescendingRankingStrategy();

        int[] indexes = strategy.top(new float[]{0.3f, 0.1f, 0.8f, 0.5f}, 2);

        assertArrayEquals(new int[]{2, 3}, indexes);
    }
}