#!/bin/bash

curl -L -o v1.24.3.tar.gz https://github.com/microsoft/onnxruntime/archive/refs/tags/v1.24.3.tar.gz

tar -xvf v1.24.3.tar.gz
INCLUDE_DIR=$(pwd)/onnxruntime-1.24.3/include/onnxruntime
OUTPUT_DIR=src/main/java

## Run jextract
jextract --target-package com.example.onnx.foreign \
  @symbols \
  --use-system-load-library \
  --header-class-name onnxruntime_c_api_h \
  --output $OUTPUT_DIR \
  $INCLUDE_DIR/core/session/onnxruntime_c_api.h

mvn clean verify

export ONNXRUNTIME_JAR=~/.m2/repository/com/microsoft/onnxruntime/onnxruntime/1.24.3/onnxruntime-1.24.3.jar

java -Djava.library.path=$ONNXRUNTIME_JAR!/ai/onnxruntime/native/osx-aarch64/libonnxruntime.dylib \
  -cp target/test-classes:target/classes:$ONNXRUNTIME_JAR \
  com.example.onnx.fer.sample.Demo