#!/usr/bin/env python3
"""Create tiny fp32 ONNX test models plus reference input/output values.

Requires: pip install onnx numpy

Emits into tests/:
  mlp.onnx           Flatten -> Gemm -> Relu -> Gemm -> Softmax  (in 1x1x4x4, out 1x3)
  mlp_io.txt         one line per value: flat input values, then a blank
                     line, then expected flat output values (computed with
                     numpy, fp32), for the C test runner to check against.

TODO(implementation): add a small Conv/MaxPool model (conv.onnx) once the
Conv codegen lands.
"""

import sys

def main() -> int:
    try:
        import numpy as np  # noqa: F401
        import onnx  # noqa: F401
    except ImportError as e:
        print(f"missing dependency: {e}. Run: pip install onnx numpy", file=sys.stderr)
        return 1

    # TODO(implementation):
    #  1. Build the MLP GraphProto with onnx.helper (fixed random seed).
    #  2. onnx.checker.check_model, then save to tests/mlp.onnx.
    #  3. Compute the reference output with plain numpy (float32 throughout)
    #     and write tests/mlp_io.txt as described above.
    print("make_test_model.py: not implemented yet", file=sys.stderr)
    return 1

if __name__ == "__main__":
    sys.exit(main())
