package com.example.onnx.fer.application;

import com.example.onnx.OnnxRuntime;
import com.example.onnx.fer.domain.exception.InferenceException;
import com.example.onnx.fer.domain.model.InferenceRequest;
import com.example.onnx.fer.infrastructure.in.ProbabilityNormalizer;
import com.example.onnx.fer.infrastructure.out.ImagePreprocessor;
import com.example.onnx.fer.infrastructure.out.ModelProvider;
import com.example.onnx.fer.infrastructure.out.OnnxRuntimeClient;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.reflect.Constructor;
import java.net.URL;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

class InferenceTest {

    @Test
    void prepareSessionShouldLoadModelAndDelegateToRuntimeClient() throws Exception {
        var runtimeClient = new FakeOnnxRuntimeClient();
        var modelProvider = new FixedModelProvider(new byte[]{1, 2, 3});
        var inference = newInference(
                runtimeClient,
                modelProvider,
                request -> new float[request.width() * request.height()],
                values -> values
        );

        inference.prepareSession(Arena.ofAuto());

        assertTrue(runtimeClient.createSessionOptionsCalled);
        assertTrue(runtimeClient.createSessionCalled);
        assertTrue(Arrays.equals(new byte[]{1, 2, 3}, runtimeClient.modelBytesPassed));
    }

    @Test
    void analyzeImageShouldWrapPreprocessFailureInInferenceException() throws Exception {
        RuntimeException rootCause = new RuntimeException("boom");
        var inference = newInference(
                new FakeOnnxRuntimeClient(),
                new FixedModelProvider(new byte[]{1}),
                request -> {
                    throw rootCause;
                },
                values -> values
        );

        URL imageUrl = new URL("https://example.com/input.png");
        InferenceRequest request = new InferenceRequest(Arena.ofAuto(), null, imageUrl);

        InferenceException exception = assertThrows(InferenceException.class, () -> inference.analyzeImage(request));

        assertSame(rootCause, exception.getCause());
        assertTrue(exception.getMessage().contains("input.png"));
    }

    @Test
    void analyzeImageOverloadShouldAlsoWrapFailures() throws Exception {
        RuntimeException rootCause = new RuntimeException("preprocess failed");
        var inference = newInference(
                new FakeOnnxRuntimeClient(),
                new FixedModelProvider(new byte[]{1}),
                request -> {
                    throw rootCause;
                },
                values -> values
        );

        URL imageUrl = new URL("https://example.com/another.png");

        InferenceException exception = assertThrows(
                InferenceException.class,
                () -> inference.analyzeImage(Arena.ofAuto(), null, imageUrl)
        );

        assertSame(rootCause, exception.getCause());
        assertTrue(exception.getMessage().contains("another.png"));
    }

    private static FERInference newInference(
            OnnxRuntimeClient runtimeClient,
            ModelProvider modelProvider,
            ImagePreprocessor imagePreprocessor,
            ProbabilityNormalizer probabilityNormalizer) throws Exception {
        Constructor<FERInference> constructor = FERInference.class.getDeclaredConstructor(InferenceRuntimeContext.class);
        constructor.setAccessible(true);
        return constructor.newInstance(new InferenceRuntimeContext(runtimeClient, modelProvider, imagePreprocessor, probabilityNormalizer));
    }

    private static final class FixedModelProvider implements ModelProvider {
        private final byte[] modelBytes;

        private FixedModelProvider(byte[] modelBytes) {
            this.modelBytes = modelBytes;
        }

        @Override
        public byte[] loadModelBytes() {
            return modelBytes;
        }
    }

    private static final class FakeOnnxRuntimeClient implements OnnxRuntimeClient {
        private boolean createSessionOptionsCalled;
        private boolean createSessionCalled;
        private byte[] modelBytesPassed;

        @Override
        public OnnxRuntime.SessionOptions createSessionOptions(Arena arena) {
            createSessionOptionsCalled = true;
            return null;
        }

        @Override
        public OnnxRuntime.Session createSession(Arena arena, byte[] modelBytes, OnnxRuntime.SessionOptions options) {
            createSessionCalled = true;
            modelBytesPassed = modelBytes;
            return null;
        }
    }
}
