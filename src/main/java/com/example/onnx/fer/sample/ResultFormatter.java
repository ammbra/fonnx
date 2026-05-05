package com.example.onnx.fer.sample;

import com.example.onnx.fer.infrastructure.in.RankingStrategy;

public class ResultFormatter {

    private final String[] emotions;
    private final RankingStrategy rankingStrategy;

    public ResultFormatter(String[] emotions, RankingStrategy rankingStrategy) {
        this.emotions = emotions;
        this.rankingStrategy = rankingStrategy;
    }

    public String formatTop(float[] probabilities, int limit) {
        int[] rankedIndexes = rankingStrategy.top(probabilities, limit);
        StringBuilder builder = new StringBuilder();
        for (int index : rankedIndexes) {
            builder.append("%s : %.1f%%<br>".formatted(emotions[index], probabilities[index] * 100));
        }
        return builder.toString();
    }
}
