package com.example.onnx;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

public interface TensorRuntimeOps {

    MemorySegment createTensor(Arena arena, MemorySegment dataSegment, Tensor.ElementType elementType, long[] shape);

    Tensor.ElementType tensorElementType(MemorySegment ortValueSegment);

    long[] tensorShape(MemorySegment ortValueSegment);
}
