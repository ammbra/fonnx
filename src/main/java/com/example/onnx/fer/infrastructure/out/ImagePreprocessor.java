package com.example.onnx.fer.infrastructure.out;

import com.example.onnx.fer.domain.model.ImagePreprocessRequest;

public interface ImagePreprocessor {

    float[] preprocess(ImagePreprocessRequest request);
}
