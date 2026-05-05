package com.example.onnx.fer.application;

import com.example.onnx.OnnxRuntime;
import com.example.onnx.Tensor;
import com.example.onnx.fer.domain.exception.InferenceException;
import com.example.onnx.fer.domain.exception.TensorShapeException;
import com.example.onnx.fer.domain.model.ImagePreprocessRequest;
import com.example.onnx.fer.domain.model.InferenceRequest;
import com.example.onnx.fer.domain.model.TensorCreateRequest;
import com.example.onnx.fer.infrastructure.math.SoftmaxProbabilityNormalizer;
import com.example.onnx.fer.infrastructure.model.ClasspathModelProvider;
import com.example.onnx.fer.infrastructure.preprocessing.GrayscaleResizeImagePreprocessor;
import com.example.onnx.fer.infrastructure.runtime.DefaultOnnxRuntimeClient;
import com.example.onnx.fer.infrastructure.in.ProbabilityNormalizer;
import com.example.onnx.fer.infrastructure.out.ImagePreprocessor;
import com.example.onnx.fer.infrastructure.out.ModelProvider;
import com.example.onnx.fer.infrastructure.out.OnnxRuntimeClient;

import java.lang.foreign.Arena;
import java.lang.foreign.ValueLayout;
import java.net.URL;
import java.util.List;
import java.util.logging.Level;
import java.util.logging.Logger;

record InferenceRuntimeContext(
        OnnxRuntimeClient runtimeClient,
        ModelProvider modelProvider,
        ImagePreprocessor imagePreprocessor,
        ProbabilityNormalizer probabilityNormalizer) {
}

public class FERInference {

    private static final Logger logger = Logger.getLogger(FERInference.class.getName());
    private static final String MODEL_PATH = "/onnx/fer/emotion-ferplus-8.onnx";
    private static final int IMAGE_SIZE = 64;

    private final OnnxRuntimeClient runtimeClient;
    private final ModelProvider modelProvider;
    private final ImagePreprocessor imagePreprocessor;
    private final ProbabilityNormalizer probabilityNormalizer;

    public FERInference() {
        this(new InferenceRuntimeContext(
                new DefaultOnnxRuntimeClient(OnnxRuntime.getInstance()),
                new ClasspathModelProvider(FERInference.class, MODEL_PATH),
                new GrayscaleResizeImagePreprocessor(),
                new SoftmaxProbabilityNormalizer()));
    }

    private FERInference(InferenceRuntimeContext dependencies) {
        this.runtimeClient = dependencies.runtimeClient();
        this.modelProvider = dependencies.modelProvider();
        this.imagePreprocessor = dependencies.imagePreprocessor();
        this.probabilityNormalizer = dependencies.probabilityNormalizer();
    }

    public OnnxRuntime.Session prepareSession(Arena arena) {
        var sessionOptions = runtimeClient.createSessionOptions(arena);
        byte[] modelBytes = modelProvider.loadModelBytes();
        return runtimeClient.createSession(arena, modelBytes, sessionOptions);
    }

    public float[] analyzeImage(Arena arena, OnnxRuntime.Session inferenceSession, URL imageUrl) {
        return analyzeImage(new InferenceRequest(arena, inferenceSession, imageUrl));
    }

    public float[] analyzeImage(InferenceRequest request) {
        try {
            float[] imageData = imagePreprocessor.preprocess(new ImagePreprocessRequest(request.imageUrl(), IMAGE_SIZE, IMAGE_SIZE));
            var tensorRequest = new TensorCreateRequest(new long[]{1, 1, IMAGE_SIZE, IMAGE_SIZE}, imageData, Tensor.ElementType.FLOAT);
            var inputTensor = Tensor.ofShape(request.arena(), tensorRequest.shape(), tensorRequest.values());
            List<Tensor> outputs = request.session().run(request.arena(), List.of(inputTensor));
            float[] rawScores = outputs.getFirst().data().toArray(ValueLayout.JAVA_FLOAT);
            if (rawScores.length == 0) {
                throw new TensorShapeException("Inference output is empty for image: " + request.imageUrl());
            }
            return probabilityNormalizer.normalize(rawScores);
        } catch (Exception exception) {
            String errorMessage = "com.example.onnx.fer.application.FerInference error for %s".formatted(request.imageUrl());
            logger.log(Level.SEVERE, errorMessage, exception);
            throw new InferenceException(errorMessage, exception);
        }
    }
}
