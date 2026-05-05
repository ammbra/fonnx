package com.example.onnx.fer.infrastructure.preprocessing;

import com.example.onnx.fer.domain.exception.InferenceException;
import com.example.onnx.fer.domain.model.ImagePreprocessRequest;
import com.example.onnx.fer.infrastructure.out.ImagePreprocessor;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.IOException;

public class GrayscaleResizeImagePreprocessor implements ImagePreprocessor {

    @Override
    public float[] preprocess(ImagePreprocessRequest request) {
        try {
            BufferedImage sourceImage = ImageIO.read(request.imageUrl());
            if (sourceImage == null) {
                throw new InferenceException("Unsupported or corrupt image: " + request.imageUrl());
            }

            BufferedImage grayscaleSource = new BufferedImage(sourceImage.getWidth(), sourceImage.getHeight(), BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D sourceGraphics = grayscaleSource.createGraphics();
            sourceGraphics.drawImage(sourceImage, 0, 0, null);
            sourceGraphics.dispose();

            BufferedImage resizedGrayscale = new BufferedImage(request.width(), request.height(), BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D resizedGraphics = resizedGrayscale.createGraphics();
            resizedGraphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            resizedGraphics.drawImage(grayscaleSource, 0, 0, request.width(), request.height(), null);
            resizedGraphics.dispose();

            float[] data = new float[request.width() * request.height()];
            resizedGrayscale.getData().getSamples(0, 0, request.width(), request.height(), 0, data);
            return data;
        } catch (IOException exception) {
            throw new InferenceException("Failed to preprocess image: " + request.imageUrl(), exception);
        }
    }
}
