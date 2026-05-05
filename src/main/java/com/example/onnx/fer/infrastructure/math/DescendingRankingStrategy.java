package com.example.onnx.fer.infrastructure.math;

import com.example.onnx.fer.infrastructure.in.RankingStrategy;

import java.util.stream.IntStream;

public class DescendingRankingStrategy implements RankingStrategy {

    @Override
    public int[] top(float[] values, int limit) {
        return IntStream.range(0, values.length)
                .boxed()
                .sorted((left, right) -> Float.compare(values[right], values[left]))
                .limit(limit)
                .mapToInt(index -> index)
                .toArray();
    }
}
