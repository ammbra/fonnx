package com.example.onnx.fer.sample;

import com.example.onnx.fer.infrastructure.math.DescendingRankingStrategy;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

class ResultFormatterTest {

    @Test
    void formatTopShouldRenderRankedEmotionsWithPercentages() {
        String[] emotions = {"neutral", "happy", "sad"};
        var formatter = new ResultFormatter(emotions, new DescendingRankingStrategy());

        String formatted = formatter.formatTop(new float[]{0.15f, 0.70f, 0.15f}, 2);

        assertTrue(formatted.startsWith("happy : 70"));
        assertTrue(formatted.contains("%<br>neutral : 15"));
        assertTrue(formatted.endsWith("%<br>"));
    }
}