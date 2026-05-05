package com.example.onnx;

import java.util.Objects;

public final class TensorRuntimeOpsProvider {

    private static volatile TensorRuntimeOps INSTANCE = new OnnxRuntimeTensorOps(OnnxRuntime.getInstance());

    private TensorRuntimeOpsProvider() {
    }

    public static TensorRuntimeOps get() {
        return INSTANCE;
    }

    public static void set(TensorRuntimeOps tensorRuntimeOps) {
        INSTANCE = Objects.requireNonNull(tensorRuntimeOps);
    }
}
