package com.example.onnx.fer.infrastructure.runtime;

import com.example.onnx.OnnxRuntime;
import com.example.onnx.fer.infrastructure.out.OnnxRuntimeClient;

import java.lang.foreign.Arena;

public class DefaultOnnxRuntimeClient implements OnnxRuntimeClient {

    private final OnnxRuntime runtime;

    public DefaultOnnxRuntimeClient(OnnxRuntime runtime) {
        this.runtime = runtime;
    }

    public DefaultOnnxRuntimeClient() {
        this(OnnxRuntime.getInstance());
    }

    @Override
    public OnnxRuntime.SessionOptions createSessionOptions(Arena arena) {
        return runtime.createSessionOptions(arena);
    }

    @Override
    public OnnxRuntime.Session createSession(Arena arena, byte[] modelBytes, OnnxRuntime.SessionOptions options) {
        return runtime.createSession(arena, modelBytes, options);
    }
}
