package com.example.onnx.fer.infrastructure.model;

import com.example.onnx.fer.domain.exception.ModelLoadException;
import com.example.onnx.fer.infrastructure.out.ModelProvider;

import java.io.IOException;
import java.net.URL;

public class ClasspathModelProvider implements ModelProvider {

    private final Class<?> resourceClass;
    private final String modelPath;

    public ClasspathModelProvider(Class<?> resourceClass, String modelPath) {
        this.resourceClass = resourceClass;
        this.modelPath = modelPath;
    }

    @Override
    public byte[] loadModelBytes() {
        URL modelUrl = resourceClass.getResource(modelPath);
        if (modelUrl == null) {
            throw new ModelLoadException("Model not found: " + modelPath);
        }
        try {
            return modelUrl.openStream().readAllBytes();
        } catch (IOException exception) {
            throw new ModelLoadException("Failed to load model", exception);
        }
    }
}
