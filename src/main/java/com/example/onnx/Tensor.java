package com.example.onnx;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

public class Tensor<T> extends Number {

    public static Tensor<Float> ofShape(Arena arena, long[] shape, float... values) {
        return new Tensor(arena, arena.allocateFrom(ValueLayout.JAVA_FLOAT, values), ElementType.FLOAT, shape);
    }

    // Keep a strong reference to prevent data segment from being reclaimed.
    private final MemorySegment dataSegment;
    final MemorySegment ortValueSegment;

    public Tensor(Arena arena, MemorySegment dataSegment, ElementType type, long[] shape) {
        this(dataSegment, TensorRuntimeOpsProvider.get().createTensor(arena, dataSegment, type, shape));
    }

    Tensor(MemorySegment dataSegment, MemorySegment ortValueSegment) {
        this.dataSegment = dataSegment;
        this.ortValueSegment = ortValueSegment;
    }

    public MemorySegment data() {
        return dataSegment;
    }

    @Override
    public int intValue() {
        throw new UnsupportedOperationException();
    }

    @Override
    public long longValue() {
        throw new UnsupportedOperationException();
    }

    @Override
    public float floatValue() {
        throw new UnsupportedOperationException();
    }

    @Override
    public double doubleValue() {
        throw new UnsupportedOperationException();
    }

    public enum ElementType {
        FLOAT(1, float.class),
        UINT8(2, byte.class),
        INT8(3, byte.class),
        UINT16(4, short.class),
        INT16(5, short.class),
        INT32(6, int.class),
        INT64(7, long.class),
        STRING(8, String.class),
        BOOL(9, boolean.class),
        FLOAT16(10, Object.class),
        DOUBLE(11, double.class),
        UINT32(12, int.class),
        UINT64(13, long.class),
        COMPLEX64(14, Object.class),
        COMPLEX128(15, Object.class),
        BFLOAT16(16, Object.class),
        FLOAT8E4M3FN(17, Object.class),
        FLOAT8E4M3FNUZ(18, Object.class),
        FLOAT8E5M2(19, Object.class),
        FLOAT8E5M2FNUZ(20, Object.class),
        UINT4(21, Object.class),
        INT4(22, Object.class),
        FLOAT4E2M1(23, Object.class);

        final int id;
        final Class<?> type;
        private static final Map<Integer, ElementType> BY_ID = Arrays.stream(values())
                .collect(Collectors.toUnmodifiableMap(elementType -> elementType.id, Function.identity()));

        ElementType(int id, Class<?> type) {
            this.id = id;
            this.type = type;
        }

        public int bitSize() {
            return switch (this) {
                case INT4, UINT4, FLOAT4E2M1 -> 4;
                case UINT8, INT8, BOOL, FLOAT8E4M3FN, FLOAT8E4M3FNUZ, FLOAT8E5M2, FLOAT8E5M2FNUZ -> 8;
                case UINT16, INT16, FLOAT16, BFLOAT16 -> 16;
                case UINT32, INT32, FLOAT -> 32;
                case UINT64, INT64, DOUBLE, COMPLEX64 -> 64;
                case COMPLEX128 -> 128;
                case STRING -> -1;
            };
        }

        public static ElementType fromOnnxId(int id) {
            ElementType elementType = BY_ID.get(id);
            if (elementType == null) {
                throw new IllegalArgumentException("Unsupported ONNX element type id: " + id);
            }
            return elementType;
        }
    }
}
