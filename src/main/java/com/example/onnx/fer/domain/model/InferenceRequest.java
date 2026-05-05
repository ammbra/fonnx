package com.example.onnx.fer.domain.model;

import com.example.onnx.OnnxRuntime;

import java.lang.foreign.Arena;
import java.net.URL;

public record InferenceRequest(Arena arena, OnnxRuntime.Session session, URL imageUrl) {
}
