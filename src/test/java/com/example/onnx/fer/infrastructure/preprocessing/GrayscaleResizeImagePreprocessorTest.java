package com.example.onnx.fer.infrastructure.preprocessing;

import com.example.onnx.fer.domain.exception.InferenceException;
import com.example.onnx.fer.domain.model.ImagePreprocessRequest;
import org.junit.jupiter.api.Test;

import java.net.MalformedURLException;
import java.net.URL;

import static org.junit.jupiter.api.Assertions.*;

class GrayscaleResizeImagePreprocessorTest {

    @Test
    void preprocessShouldReturnResizedFlatGrayArray() throws MalformedURLException {
        var preprocessor = new GrayscaleResizeImagePreprocessor();
        URL imageUrl = new URL("https://dev.java/assets/images/java-logo-vector.png");


        float[] values = preprocessor.preprocess(new ImagePreprocessRequest(imageUrl, 64, 64));

        assertEquals(64 * 64, values.length);
    }

    @Test
    void preprocessShouldThrowInferenceExceptionForMissingFile() throws MalformedURLException {
        var preprocessor = new GrayscaleResizeImagePreprocessor();

        URL missingImageUrl = new URL("https://example.com/input.png");

        InferenceException exception = assertThrows(
                InferenceException.class,
                () -> preprocessor.preprocess(new ImagePreprocessRequest(missingImageUrl, 64, 64))
        );

        assertTrue(exception.getMessage().contains("Failed to preprocess image"));
    }
}
