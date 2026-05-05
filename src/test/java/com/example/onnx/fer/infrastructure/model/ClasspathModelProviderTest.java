package com.example.onnx.fer.infrastructure.model;

import com.example.onnx.fer.domain.exception.ModelLoadException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ClasspathModelProviderTest {

    @Test
    void loadModelBytesShouldReadModelFromClasspath() {
        var provider = new ClasspathModelProvider(ClasspathModelProviderTest.class, "/onnx/fer/emotion-ferplus-8.onnx");

        byte[] modelBytes = provider.loadModelBytes();

        assertTrue(modelBytes.length > 0);
    }

    @Test
    void loadModelBytesShouldThrowWhenModelDoesNotExist() {
        var provider = new ClasspathModelProvider(ClasspathModelProviderTest.class, "/onnx/fer/missing-model.onnx");

        ModelLoadException exception = assertThrows(ModelLoadException.class, provider::loadModelBytes);

        assertTrue(exception.getMessage().contains("Model not found"));
    }
}
