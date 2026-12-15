CXX ?= g++
ORT_INCLUDE ?= .
HEADER = $(ORT_INCLUDE)/onnxruntime_c_api.h
HEADER_SHA = d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae

fir.so: snake.cc $(HEADER)
	$(CXX) -I$(ORT_INCLUDE) -std=c++17 -O3 -march=native -mprefer-vector-width=512 -shared -fPIC -fopenmp-simd -ffast-math -ffp-contract=off $< -o $@ -lm

./onnxruntime_c_api.h:
	curl -fsSL https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/include/onnxruntime/core/session/onnxruntime_c_api.h -o $@.tmp
	printf '%s  %s\n' '$(HEADER_SHA)' '$@.tmp' | sha256sum -c -
	mv $@.tmp $@
