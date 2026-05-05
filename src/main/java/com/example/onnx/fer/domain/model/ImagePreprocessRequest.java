package com.example.onnx.fer.domain.model;

import java.net.URL;

public record ImagePreprocessRequest(URL imageUrl, int width, int height) {
}
