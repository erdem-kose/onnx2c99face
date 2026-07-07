#!/usr/bin/env python3
"""Create tiny fp32 ONNX test models plus reference input/output values.

Requires: pip install onnx numpy

Emits into tests/:
  mlp.onnx           Flatten -> Gemm -> Relu -> Gemm -> Softmax  (in 1x1x4x4, out 1x3)
  mlp_io.txt         one line per value: flat input values, then a blank
                     line, then expected flat output values (computed with
                     numpy, fp32), for the C test runner to check against.
  conv.onnx          Conv -> Relu -> MaxPool -> Flatten -> MatMul -> Add
                     (in 1x1x8x8, out 1x5)
  conv_io.txt        same format as mlp_io.txt.
"""

import os
import sys

TESTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")


def write_io(path, x, y):
    """Writes flat input values, a blank line, then flat expected outputs."""
    with open(path, "w", newline="\n") as f:
        for v in x.reshape(-1):
            f.write("%.9e\n" % float(v))
        f.write("\n")
        for v in y.reshape(-1):
            f.write("%.9e\n" % float(v))


def make_mlp(np, onnx, helper, TensorProto, numpy_helper):
    """Flatten -> Gemm -> Relu -> Gemm -> Softmax, in (1,1,4,4) -> out (1,3)."""
    rng = np.random.default_rng(42)
    w1 = (rng.standard_normal((8, 16)) * 0.5).astype(np.float32)
    b1 = (rng.standard_normal(8) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((3, 8)) * 0.5).astype(np.float32)
    b2 = (rng.standard_normal(3) * 0.1).astype(np.float32)

    nodes = [
        helper.make_node("Flatten", ["x"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W1", "B1"], ["fc1"], transB=1),
        helper.make_node("Relu", ["fc1"], ["act1"]),
        helper.make_node("Gemm", ["act1", "W2", "B2"], ["fc2"], transB=1),
        helper.make_node("Softmax", ["fc2"], ["y"], axis=-1),
    ]

    # W1/B1/W2 use raw_data (numpy_helper); B2 uses packed float_data via
    # make_tensor(raw=False) so both TensorProto payload forms are exercised.
    initializers = [
        numpy_helper.from_array(w1, name="W1"),
        numpy_helper.from_array(b1, name="B1"),
        numpy_helper.from_array(w2, name="W2"),
        helper.make_tensor("B2", TensorProto.FLOAT, [3], b2.tolist(), raw=False),
    ]

    graph = helper.make_graph(
        nodes,
        "mlp",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)],
        producer_name="onnx2c99-tests",
    )
    model.ir_version = 8
    # No onnx.checker.check_model here: its native extension is known to
    # crash (0xC0000005) on some Windows onnx/protobuf combinations, and the
    # end-to-end numeric test validates the model anyway.
    onnx.save(model, os.path.join(TESTS_DIR, "mlp.onnx"))

    # numpy fp32 reference
    x = rng.standard_normal((1, 1, 4, 4)).astype(np.float32)
    flat = x.reshape(1, 16)
    fc1 = flat @ w1.T + b1
    act1 = np.maximum(fc1, np.float32(0.0))
    fc2 = act1 @ w2.T + b2
    e = np.exp(fc2 - fc2.max(axis=-1, keepdims=True))
    y = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
    write_io(os.path.join(TESTS_DIR, "mlp_io.txt"), x, y)
    print("wrote tests/mlp.onnx, tests/mlp_io.txt")


def make_conv(np, onnx, helper, TensorProto, numpy_helper):
    """Conv -> Relu -> MaxPool -> Flatten -> MatMul -> Add,
    in (1,1,8,8) -> out (1,5)."""
    rng = np.random.default_rng(7)
    wc = (rng.standard_normal((4, 1, 3, 3)) * 0.5).astype(np.float32)
    bc = (rng.standard_normal(4) * 0.1).astype(np.float32)
    wm = (rng.standard_normal((64, 5)) * 0.3).astype(np.float32)
    bm = (rng.standard_normal(5) * 0.1).astype(np.float32)

    nodes = [
        helper.make_node(
            "Conv", ["x", "Wc", "Bc"], ["conv"],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1],
            dilations=[1, 1],
        ),
        helper.make_node("Relu", ["conv"], ["act"]),
        helper.make_node(
            "MaxPool", ["act"], ["pool"], kernel_shape=[2, 2], strides=[2, 2]
        ),
        helper.make_node("Flatten", ["pool"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "Wm"], ["mm"]),
        helper.make_node("Add", ["mm", "Bm"], ["y"]),
    ]

    initializers = [
        numpy_helper.from_array(wc, name="Wc"),
        numpy_helper.from_array(bc, name="Bc"),
        numpy_helper.from_array(wm, name="Wm"),
        numpy_helper.from_array(bm, name="Bm"),
    ]

    graph = helper.make_graph(
        nodes,
        "convnet",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)],
        producer_name="onnx2c99-tests",
    )
    model.ir_version = 8
    # See make_mlp for why there is no onnx.checker.check_model call.
    onnx.save(model, os.path.join(TESTS_DIR, "conv.onnx"))

    # numpy fp32 reference
    x = rng.standard_normal((1, 1, 8, 8)).astype(np.float32)

    # Conv 3x3, pads 1, stride 1 -> (1,4,8,8)
    xp = np.zeros((1, 1, 10, 10), dtype=np.float32)
    xp[:, :, 1:9, 1:9] = x
    conv = np.zeros((1, 4, 8, 8), dtype=np.float32)
    for m in range(4):
        acc = np.full((8, 8), bc[m], dtype=np.float32)
        for c in range(1):
            for ky in range(3):
                for kx in range(3):
                    acc += xp[0, c, ky:ky + 8, kx:kx + 8] * wc[m, c, ky, kx]
        conv[0, m] = acc
    act = np.maximum(conv, np.float32(0.0))

    # MaxPool 2x2 stride 2 -> (1,4,4,4)
    pool = act.reshape(1, 4, 4, 2, 4, 2).max(axis=(3, 5))

    flat = pool.reshape(1, 64)
    y = (flat @ wm + bm).astype(np.float32)
    write_io(os.path.join(TESTS_DIR, "conv_io.txt"), x, y)
    print("wrote tests/conv.onnx, tests/conv_io.txt")


def main() -> int:
    try:
        import numpy as np
        import onnx
        from onnx import helper, TensorProto, numpy_helper
    except ImportError as e:
        print(f"missing dependency: {e}. Run: pip install onnx numpy", file=sys.stderr)
        return 1

    os.makedirs(TESTS_DIR, exist_ok=True)
    make_mlp(np, onnx, helper, TensorProto, numpy_helper)
    make_conv(np, onnx, helper, TensorProto, numpy_helper)
    return 0


if __name__ == "__main__":
    sys.exit(main())
