# FERONNX

This project demonstrates **facial expression recognition (FER)** on Java using a local ONNX Runtime binding and a layered architecture.
Is derived from the work done in https://github.com/openjdk/babylon/tree/code-reflection/cr-examples/onnx.

## Prerequisites

Before running the project, make sure you have:

- JDK 25 (the project compiles with `source/target` set to `25` in `pom.xml`)
- Apache Maven 3.9+
- A supported OS/architecture for ONNX Runtime native binaries (the project uses `com.microsoft.onnxruntime:onnxruntime:1.24.3` at runtime)

## What this project does

At runtime, the app:
1. Loads an ONNX FER model from classpath resources.
2. Lets you pick example images in a Swing UI.
3. Preprocesses each image to the model input format (grayscale + resize to 64x64).
4. Runs inference through ONNX Runtime.
5. Applies softmax to output scores.
6. Ranks and formats top emotion predictions for display.

## Layered architecture

The FER feature is organized into clear layers under `src/main/java/com/example/onnx/fer`.

###  UI layer (`fer.sample`)
Responsible for user interaction and presentation only.

- `Demo` — Swing application entry point and screen workflow.
- `SelectionController` — selected-image state management.
- `ResultFormatter` — display formatting for ranked probabilities.

### 2) Application layer (`fer.application`)
Coordinates use cases and orchestrates dependencies. `FERInference` is responsible of:
    - preprocess image
    - create tensor
    - call inference session
    - normalize output
    - convert technical failures into domain exceptions

### Domain layer (`fer.domain`)
Holds domain data contracts and domain-specific exceptions.

- `domain.model`
    - `InferenceRequest`
    - `ImagePreprocessRequest`
    - `TensorCreateRequest`
- `domain.exception`
    - `InferenceException`
    - `ModelLoadException`
    - `TensorShapeException`

### Infrastructure layer (`fer.infrastructure`)
Provides concrete implementations of ports.

- `infrastructure.runtime`
    - `DefaultOnnxRuntimeClient`
- `infrastructure.model`
    - `ClasspathModelProvider`
- `infrastructure.preprocessing`
    - `GrayscaleResizeImagePreprocessor`
- `infrastructure.math`
    - `SoftmaxProbabilityNormalizer`
    - `DescendingRankingStrategy`
- `infrastructure.out`
    - `OnnxRuntimeClient`
    - `ModelProvider`
    - `ImagePreprocessor`
- `infrastructure.in`
    - `ProbabilityNormalizer`
    - `RankingStrategy`

### ONNX runtime adapter layer (`com.example.onnx`)
Low-level integration with ONNX Runtime and tensor/runtime abstractions.

- `OnnxRuntime` — runtime/session/tensor interop with native bindings.
- `Tensor` — tensor value object used for model inputs/outputs.
- `TensorRuntimeOps`, `OnnxRuntimeTensorOps`, `TensorRuntimeOpsProvider` — pluggable tensor runtime operations.

## High-level flow

`Demo (UI)`→ `FERInference (Application)`→ `Infrastructure implementations`→ `OnnxRuntime/Tensor adapter`→ model output back to UI formatting.

