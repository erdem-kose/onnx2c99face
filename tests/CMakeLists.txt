# End-to-end test: generate a tiny MLP .onnx (requires Python + onnx pkg),
# convert it with onnx2c99, compile the generated C99, and compare outputs
# against reference values produced at model-creation time.
#
# TODO(implementation): wire this up once the converter works. Sketch:
#   1. add_test running scripts/make_test_model.py -> tests/mlp.onnx +
#      tests/mlp_expected.txt (input + expected output values)
#   2. add_test running $<TARGET_FILE:onnx2c99> tests/mlp.onnx -o ...
#   3. add_executable(test_mlp tests/test_runner.c generated mlp.c) with
#      -std=c99 -Wall -Wextra -Wpedantic -Werror to enforce docs/CODEGEN.md
#   4. add_test running test_mlp, which checks max abs error < 1e-5
