"""Generate ONNX fixtures and golden outputs for the extended DeepFM op subset.

Run from repository root:
    python deepfm/testdata/gen_extra_ops.py
"""
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def init(name, arr):
    return numpy_helper.from_array(np.asarray(arr), name=name)


def make_model(name, nodes, inputs, outputs, initializers, opset=20):
    graph = helper.make_graph(
        nodes,
        name,
        inputs,
        outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="boostree-extra-ops-fixture",
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    path = os.path.join(OUT_DIR, name)
    onnx.save(model, path)
    return path


def run_ort(path, feeds):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    return sess.run(names, feeds)


def write_case(cases, key, path, feeds, outs):
    expected = [float(v) for v in np.asarray(outs[0]).reshape(-1)]
    ins = []
    for name, arr in feeds.items():
        a = np.asarray(arr)
        ins.append({
            "name": name,
            "dtype": "float32" if a.dtype == np.float32 else "int64",
            "shape": list(a.shape),
            "data": [float(v) for v in a.reshape(-1)] if a.dtype == np.float32 else [int(v) for v in a.reshape(-1)],
        })
    cases[key] = {
        "file": os.path.basename(path),
        "inputs": ins,
        "expected": expected,
    }


def main():
    cases = {}
    x_in = helper.make_tensor_value_info("x_num", TensorProto.FLOAT, ["batch", 4])

    # 1) Extended activations: Gelu (none/tanh), Erf, HardSwish, Mish, Softplus.
    nodes = [
        helper.make_node("Gelu", ["x_num"], ["g1"], name="gelu_none", approximate="none"),
        helper.make_node("Gelu", ["x_num"], ["g2"], name="gelu_tanh", approximate="tanh"),
        helper.make_node("Erf", ["x_num"], ["e"], name="erf"),
        helper.make_node("HardSwish", ["x_num"], ["h"], name="hardswish"),
        helper.make_node("Mish", ["x_num"], ["m"], name="mish"),
        helper.make_node("Softplus", ["x_num"], ["sp"], name="softplus"),
        helper.make_node("Add", ["g1", "g2"], ["a1"], name="add1"),
        helper.make_node("Add", ["a1", "e"], ["a2"], name="add2"),
        helper.make_node("Add", ["a2", "h"], ["a3"], name="add3"),
        helper.make_node("Add", ["a3", "m"], ["a4"], name="add4"),
        helper.make_node("Add", ["a4", "sp"], ["prob"], name="add5"),
    ]
    out = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 4])
    p = make_model("extra_unary.onnx", nodes, [x_in], [out], [], opset=20)
    xs = np.array([
        [-2.5, -0.75, 0.0, 1.25],
        [0.3, 2.0, -1.1, 4.5],
        [-4.0, 0.6, 1.8, -0.2],
    ], dtype=np.float32)
    write_case(cases, "unary", p, {"x_num": xs}, run_ort(p, {"x_num": xs}))

    # 2) Softmax / LogSoftmax / LayerNormalization.
    scale = np.array([1.2, -0.5, 0.75, 2.0], dtype=np.float32)
    bias = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    nodes = [
        helper.make_node("Softmax", ["x_num"], ["sm"], name="softmax", axis=1),
        helper.make_node("LogSoftmax", ["x_num"], ["lsm"], name="logsoftmax", axis=1),
        helper.make_node("LayerNormalization", ["x_num", "ln_scale", "ln_bias"], ["ln"], name="layernorm", axis=-1, epsilon=1e-5),
        helper.make_node("Add", ["sm", "lsm"], ["a1"], name="add1"),
        helper.make_node("Add", ["a1", "ln"], ["prob"], name="add2"),
    ]
    out = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 4])
    inits = [init("ln_scale", scale), init("ln_bias", bias)]
    p = make_model("extra_softmax_ln.onnx", nodes, [x_in], [out], inits, opset=20)
    ys = np.array([
        [1.0, 2.0, -1.0, 0.5],
        [-0.2, 0.3, 0.8, -1.5],
        [3.0, -2.0, 0.1, 0.4],
    ], dtype=np.float32)
    write_case(cases, "softmax_ln", p, {"x_num": ys}, run_ort(p, {"x_num": ys}))

    # 3) LayerNormalization 3-output variant + dynamic Expand.
    nodes = [
        helper.make_node("LayerNormalization", ["x_num", "ln_scale", "ln_bias"], ["ln_y", "ln_mean", "ln_inv"], name="layernorm3", axis=-1, epsilon=1e-5),
        helper.make_node("Shape", ["x_num"], ["x_shape"], name="shape"),
        helper.make_node("Expand", ["ln_mean", "x_shape"], ["mean_exp"], name="expand_mean"),
        helper.make_node("Expand", ["ln_inv", "x_shape"], ["inv_exp"], name="expand_inv"),
        helper.make_node("Add", ["ln_y", "mean_exp"], ["a1"], name="add1"),
        helper.make_node("Add", ["a1", "inv_exp"], ["prob"], name="add2"),
    ]
    out = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 4])
    p = make_model("extra_ln3_expand.onnx", nodes, [x_in], [out], inits, opset=20)
    write_case(cases, "ln3_expand", p, {"x_num": ys}, run_ort(p, {"x_num": ys}))

    # 4) GatherElements, Tile, Split (explicit sizes), Min/Max broadcast.
    idx_in = helper.make_tensor_value_info("idx", TensorProto.INT64, ["batch", 4])
    repeats = np.array([1, 2], dtype=np.int64)
    split_sizes = np.array([4, 4], dtype=np.int64)
    cmin = np.array([0.0, 0.2, -0.5, 1.0], dtype=np.float32)
    cmax = np.array([-0.1, 0.5, 0.0, 0.8], dtype=np.float32)
    nodes = [
        helper.make_node("GatherElements", ["x_num", "idx"], ["g"], name="gather_elements", axis=1),
        helper.make_node("Tile", ["g", "repeats"], ["t"], name="tile"),
        helper.make_node("Split", ["t", "split_sizes"], ["sa", "sb"], name="split", axis=1),
        helper.make_node("Add", ["sa", "sb"], ["s"], name="add1"),
        helper.make_node("Min", ["s", "cmin"], ["mn"], name="min"),
        helper.make_node("Max", ["mn", "cmax"], ["prob"], name="max"),
    ]
    out = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 4])
    inits = [init("repeats", repeats), init("split_sizes", split_sizes), init("cmin", cmin), init("cmax", cmax)]
    p = make_model("extra_shape_ops.onnx", nodes, [x_in, idx_in], [out], inits, opset=20)
    xs2 = np.array([
        [1.5, -0.5, 0.25, 2.0],
        [-1.0, 0.75, 1.25, -0.25],
    ], dtype=np.float32)
    idxs = np.array([
        [3, 2, 1, 0],
        [1, 1, 0, 3],
    ], dtype=np.int64)
    write_case(cases, "shape_ops", p, {"x_num": xs2, "idx": idxs}, run_ort(p, {"x_num": xs2, "idx": idxs}))

    # 5) Split default equal-sized chunks (opset 18 num_outputs).
    x6 = helper.make_tensor_value_info("x_num", TensorProto.FLOAT, ["batch", 6])
    nodes = [
        helper.make_node("Split", ["x_num"], ["sa", "sb", "sc"], name="split_even", axis=1, num_outputs=3),
        helper.make_node("Add", ["sa", "sb"], ["s1"], name="add1"),
        helper.make_node("Add", ["s1", "sc"], ["prob"], name="add2"),
    ]
    out = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 2])
    p = make_model("extra_split_even.onnx", nodes, [x6], [out], [], opset=20)
    xs6 = np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [-1.0, 0.5, 2.0, -3.0, 0.0, 1.5],
    ], dtype=np.float32)
    write_case(cases, "split_even", p, {"x_num": xs6}, run_ort(p, {"x_num": xs6}))

    # 6) Swish (opset 24).
    out4 = helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["batch", 4])
    nodes = [helper.make_node("Swish", ["x_num"], ["prob"], name="swish")]
    p = make_model("extra_swish.onnx", nodes, [x_in], [out4], [], opset=24)
    try:
        outs = run_ort(p, {"x_num": ys})
    except Exception as exc:  # pragma: no cover - depends on ORT opset support
        print("ORT cannot execute Swish opset 24, computing reference with numpy:", exc)
        vals = ys * (1.0 / (1.0 + np.exp(-ys)))
        outs = [vals]
    write_case(cases, "swish", p, {"x_num": ys}, outs)

    # 7) Batch-axis reduction must disable row-parallel chunking.
    nodes = [
        helper.make_node("ReduceMean", ["x_num", "reduce_axes"], ["prob"], name="batch_mean", keepdims=1),
    ]
    out_red = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 4])
    p = make_model("extra_batch_reduce.onnx", nodes, [x_in], [out_red], [init("reduce_axes", np.array([0], dtype=np.int64))], opset=20)
    yb = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ], dtype=np.float32)
    write_case(cases, "unsafe_reduce", p, {"x_num": yb}, run_ort(p, {"x_num": yb}))
    with open(os.path.join(OUT_DIR, "extra_ops.json"), "w") as f:
        json.dump(cases, f, indent=2)
    print("wrote extra_ops.json with", list(cases))


if __name__ == "__main__":
    main()
