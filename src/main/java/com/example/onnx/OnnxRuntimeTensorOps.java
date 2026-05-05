package com.example.onnx;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

public class OnnxRuntimeTensorOps implements TensorRuntimeOps {

    private final OnnxRuntime runtime;

    public OnnxRuntimeTensorOps(OnnxRuntime runtime) {
        this.runtime = runtime;
    }

    @Override
    public MemorySegment createTensor(Arena arena, MemorySegment dataSegment, Tensor.ElementType elementType, long[] shape) {
        return runtime.createTensor(arena, dataSegment, elementType, shape);
    }

    @Override
    public Tensor.ElementType tensorElementType(MemorySegment ortValueSegment) {
        return runtime.tensorElementType(ortValueSegment);
    }

    @Override
    public long[] tensorShape(MemorySegment ortValueSegment) {
        return runtime.tensorShape(ortValueSegment);
    }
}
