package com.example.onnx.fer.infrastructure.out;

import com.example.onnx.OnnxRuntime;

import java.lang.foreign.Arena;

public interface OnnxRuntimeClient {

    OnnxRuntime.SessionOptions createSessionOptions(Arena arena);

    OnnxRuntime.Session createSession(Arena arena, byte[] modelBytes, OnnxRuntime.SessionOptions options);
}
