# Boostree

**一个用于梯度提升决策树的高性能纯Go推理引擎**

[![GoDoc](https://godoc.org/github.com/llgoer/boostree?status.png)](https://godoc.org/github.com/llgoer/boostree)
[![Go Report Card](https://goreportcard.com/badge/github.com/llgoer/boostree)](https://goreportcard.com/report/github.com/llgoer/boostree)

![Logo](logo.png)

[English](README.md) | 简体中文

## 简介

Boostree 是一个用于梯度提升决策树（GBDT）的高性能纯 Go 推理引擎。它使 Go 程序可以直接加载并运行主流框架训练出的模型，无需 C API 绑定或动态链接库。

本仓库提供三个包：

- 根包 `boostree`：保留长期使用的统一 `Ensemble` API，支持 LightGBM、旧版 XGBoost 二进制模型、scikit-learn pickle 模型以及现代 XGBoost 模型。加载函数会自动识别 XGBoost JSON/UBJSON/ONNX 格式。
- `xgb` 包：面向现代 XGBoost 模型的独立 `float32` 原生推理运行时，支持 XGBoost 1.6+/2.x/3.x 的 JSON、UBJSON 以及 `TreeEnsemble` / `TreeEnsembleClassifier` / `TreeEnsembleRegressor` ONNX 模型。
- `deepfm` 包：纯 Go ONNX 子集执行器，用于运行 ONNX DeepFM（及类似 FM/MLP）神经图模型，无需 cgo 或 ONNX Runtime。

**注意**：在 `1.0.0` 发布之前，API 仍可能调整。

## 功能特性

- 通用能力：
  - 并行批量预测（`PredictDense`、`PredictCSR`）
  - 支持 logistic、softmax、exponential、hinge 及自定义目标函数转换
  - 支持叶子节点索引预测
  - 模型对象不可变，可安全并发预测
  - 加载模型时进行严格结构校验
- 现代 `xgb` 推理内核：
  - 紧凑 BFS arena 布局、无分支数值分裂 key 比较、固定深度 16 行锁步遍历；类别分裂/超深树自动回退标量遍历
  - 单行/小批量 16 棵树锁步（一次编码行 key 表复用），以及可复用的进程级 worker pool
  - 256 行分块预测与 `PredictOptions.Workers` 并行（>=256 行自动并行，单行累加顺序确定）
  - 目标函数变换并行化（复用 `PredictOptions.Workers`）
  - dense 与 CSR 稀疏预测（`PredictCSR` / `PredictRawCSR`），稀疏行按块致密化，缺失项视为 missing；宽稀疏行复用缓冲区、按行仅重置触及列
  - 逐样本 `PredictOptions.BaseMargin` 覆盖 `base_score`，支持 tree/DART/gblinear
  - 可选训练统计加载（`LoadOptions{KeepStats: true}`）、XGBoost 3.5 QuadratureTreeSHAP（`PredictContribs`、`PredictInteractions`，支持标量树与 vector-leaf 树）、近似贡献（`ApproxContribs`）及 `FeatureImportance`（`Weight`、`TotalGain`、`Gain`、`TotalCover`、`Cover`）
  - 推理内核的 property 测试、fuzz 测试与 benchmark
- 现代 XGBoost（`xgb` 包及根包自动识别）：
  - 支持原生 JSON 与 UBJSON 模型格式，JSON 支持裸 `NaN`、`Infinity`、`-Infinity` 数值字面量
  - 与 XGBoost 3.x 对齐的 `float32` 预测语义
  - 按目标函数对 `base_score` 执行 margin 转换（`ProbToMargin`）
  - 默认按 `best_iteration+1` 截断，并支持显式迭代范围
  - 支持 `iteration_indptr`、`tree_info`、`num_parallel_tree`
  - 数值分裂使用严格 `<`，支持 NaN/默认子节点缺失值处理
  - 支持类别分裂（`split_type`、`categories_*`）
  - 支持 vector-leaf 多目标树（`size_leaf_vector > 1` / `multi_output_tree`），兼容 XGBoost 2.x 的 `base_weights` 布局与 3.5 的 `leaf_weights` + 叶子映射布局；数值型 vector-leaf 树走紧凑 arena/锁步内核
  - 标量树的 `base_weights` 延迟解码，JSON `sum_hessian`/`loss_changes` 统计单遍解析
  - 支持 DART 的 `weight_drop`（现代与 legacy `dart` JSON 结构）
  - 支持 `gblinear` JSON 模型
  - 支持的目标函数：`binary:logistic`、`reg:logistic`、`binary:logitraw`、`multi:softprob`、`multi:softmax`、`count:poisson`、`reg:gamma`、`reg:tweedie`、`reg:squaredlog1perror`、`binary:hinge`、`survival:aft`、`survival:cox`、`reg:normal`、`reg:quantileerror`、`reg:expectileerror`（多 alpha 排序/累积 SoftPlus 变换与向量 `ProbToMargin`），以及恒等映射的回归/排序目标函数
- ONNX 导入（`xgb` 包及根包自动识别）：
  - 支持 `TreeEnsemble`（ai.onnx.ml opset 5）以及 `OnnxMLTools` / XGBoost 导出的 `TreeEnsembleClassifier` 与 `TreeEnsembleRegressor`
  - 支持二分类 logistic、多分类 softmax、回归与多输出（多 target / vector-leaf；`aggregate_function` 支持 `SUM`、`AVERAGE`）
  - 支持 `LEAF`、`BRANCH_LT`、`BRANCH_LEQ`、`BRANCH_GT`、`BRANCH_GTE`、`BRANCH_EQ`、`BRANCH_NEQ` 节点，以及基于精确浮点 `membership_values` 的 `BRANCH_MEMBER` 节点；支持缺失值分支跟踪，未知节点模式会在构建树之前明确拒绝
  - 支持 `nodes_values`、`target_weights`、`class_weights` 与 `base_values` 的 `*_as_tensor` 属性变体
  - 支持无状态包装节点 `Identity` / `Cast` / `ZipMap` / `Reshape` / `Flatten` 与单输入 `Concat`；`ZipMap` 包装时仍返回树输出的概率张量语义（不返回 ONNX map）；`Reshape`/`Flatten` 保持行主序特征顺序；不支持的节点会报出具体 `op_type` 和节点名
  - 纯 Go 解析 protobuf，不依赖 ONNX Runtime
- DeepFM ONNX 神经图推理（`deepfm` 包）：
  - 纯 Go ONNX 子集执行器（无 cgo / ONNX Runtime）：`Gather`/`GatherElements`、`Concat`、`Reshape`/`Shape`/`Slice`/`Squeeze`/`Unsqueeze`/`Flatten`/`Transpose`/`Expand`/`Tile`、`Split`、逐元素 `Add`/`Sub`/`Mul`/`Div`/`Pow`/`Min`/`Max`、`Clip`、`ReduceSum`/`ReduceMean`、`Softmax`/`LogSoftmax`、`MatMul`、`Gemm`、`BatchNormalization`（推理态）、`Relu`/`Sigmoid`/`Tanh`/`LeakyRelu`/`Gelu`/`Erf`/`HardSwish`/`Swish`/`Mish`/`Softplus`、`Dropout`（推理态）、`LayerNormalization`、`Identity`/`Cast`/`Constant`
  - Workspace arena 与张量/临时缓冲池化，加载期折叠 `BatchNormalization`、消除 `Identity` 别名、融合 `Gemm → BatchNormalization → 激活` 链、预编译热路径属性、为 `transB=1` 常量权重预转置 B，并复用张量形状/元素数缓存；预热后 `PredictOne`/`Predict` 零分配（DeepFM fixture 上 0 B/op、0 allocs/op），单行推理约 6–8 µs/op（基线 ~32 µs/op）
  - 逐元素广播标量/同形/行向量快路径、2D `MatMul` k-major 累加、末轴 `Slice` 连续拷贝与连续轴 `ReduceSum`/`ReduceMean` 快路径；批量并行路径复用任务/结果池，64 行 `Workers=4` 降至 64 B/op、4 allocs/op
  - 批量 `Predict` 支持按行并行（`PredictOptions.Workers`；`0` 自动，仅在动态 batch 且行间无耦合的计算图上启用，batch≥32 时分块并行；`PredictOne` 与固定 batch 模型始终串行，含 batch 轴归约的图自动回退串行）
  - 支持两输入（`x_cat` int64 + `x_num` float32）与单输入（`input_features` float32）DeepFM 导出、动态 batch、模型内数值标准化/PCA、先验 logit 偏移
  - 显式输入/输出契约：`InputSpec` / `OutputSpec` / `ValidateFeatureLayout`，`PlattParams` / `ValidatePlatt` 与 `OutputSpec.CalibrateInPlace`（logit 模型先 sigmoid 再 Platt，各自最多执行一次）
  - opset 17 导出模型与 ONNX Runtime 数值对齐（容差 `1e-4`）；提供可选 `ApplyPlatt` / `ApplyPlattInPlace` 后处理 helper
- 部署、导出、诊断与工具：
  - 可操作的 `xgb.LoadError`（格式、支持等级、`hint:` 提示）与 `xgb.SupportTable()`；旧版 `xgbin` 解析增加字符串/切片/树/节点上限硬保护
  - 模型探测 `xgb.ProbeFile` / `xgb.ProbeBytes`（`ProbeReport`：格式、支持等级、元信息、输出/特征契约、warnings、可操作的 `Reason`/`Hint`）
  - 显式契约：`Model.OutputSpec()`（`OutputKind`）、`FeatureSpec` / `FeatureSchema` / `ValidateFeatureSchema`（`MissingPolicy=nan_only`）、`ModelInfo`、`Format()`、`Source()`
  - `xgb.Reloadable` 热更新（原子快照切换、失败保留旧模型、并发安全），并提供 `Snapshot()` / `LastError()` / `ReloadWithVersion` / `ReloadBytesWithVersion` 以观测版本与来源
  - `Model.ExportXGBoostJSON[File]` 与 `Model.ExportONNX[File]`（标量数值树，含 DART 权重与 base_score 逆变换）
  - `Model.QuantizeThresholds`（按特征 int8 仿射量化阈值，叶子不变）与 `CheckQuantizedParity[WithGate]` parity 门禁
  - profiling（`ProfileWalk`、`ProfileDense`）、结构统计（`TreeStats`）、文本/DOT dump（`DumpText`、`DumpDOT`）、`FeatureImportanceNamed` 与 `ExpectedValue`
  - `cmd/compare` 带配对 Bootstrap 的带标签评测；`cmd/xgb-inspect` 基于 `ProbeReport` 输出 JSON、树统计与特征重要性；`cmd/xgb-convert` 支持 ONNX ↔ XGBoost JSON 转换与一致性校验
- 旧版 XGBoost 二进制模型：
  - 支持 `gbtree`、`gblinear`、`dart`
  - 支持多分类及缺失值（`NaN`）
- LightGBM（[仓库](https://github.com/Microsoft/LightGBM)），含 4.x：
  - 支持 `text` 和 `JSON` 模型格式，兼容模型版本 `v2`、`v3`、`v4`
  - 支持 `gbdt`、`rf` 和 `dart`；JSON 模型现在同样支持目标函数转换（与 text 共用转换选择逻辑）
  - 支持 linear tree（`is_linear=1`：`leaf_const`、`leaf_features`、`leaf_coeff`，含单叶子线性树；线性叶子引用的特征缺失时回退 `leaf_value`，与 LightGBM 一致）
  - 支持多分类预测与类别特征优化（one-hot 与 bitset）
  - 支持目标函数/转换：`regression`（含 `sqrt`）、`regression_l1`、`huber`、`fair`、`mape`、`quantile`、`poisson`、`gamma`、`tweedie`、`binary`（`sigmoid:<slope>`）、`multiclass`、`multiclassova`、`cross_entropy`、`cross_entropy_lambda`、`lambdarank`、`rank_xendcg`、`custom`，以及 LightGBM 目标别名（`mse`、`l1`、`softmax`、`ova`、`xentropy`、`xentlambda` 等）
- scikit-learn（[仓库](https://github.com/scikit-learn/scikit-learn)）树模型（含 1.10）：
  - 支持 pickle 协议 `0`、`4`、`5`，兼容 NumPy 1.x/2.x 结构化 dtype
  - 支持 `GradientBoostingClassifier` / `GradientBoostingRegressor`：现代 `DummyClassifier` / `DummyRegressor` / `"zero"` 初始化、log-loss 与 exponential link、多分类 softmax、回归损失、early stopping 实际模型形状以及 `float32` 输入语义
  - 支持 `DecisionTree*`、`ExtraTree*`、`RandomForest*`、`ExtraTrees*` 分类/回归，包括 scikit-learn 1.10 类别分裂（bitset 与 hash）、缺失值和 ordinal 类别编码
  - 支持 `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`：类别特征、缺失值路由、baseline、identity/logit/softmax/log link
  - 通过 `loadTransformation` 可选应用目标转换（logistic、softmax、half-logit、exponential），或输出 raw margin

## 使用方式

```sh
go get github.com/llgoer/boostree
```

统一 API 示例：

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree"
)

func main() {
	useTransformation := true
	model, err := boostree.LGEnsembleFromFile("lightgbm_model.txt", useTransformation)
	if err != nil {
		panic(err)
	}

	fvals := []float64{1.0, 2.0, 3.0}
	p := model.PredictSingle(fvals, 0)
	fmt.Printf("Prediction for %v: %f\n", fvals, p)
}
```

对于 XGBoost 模型，`boostree.XGEnsembleFromFile` 同时接受旧版二进制模型以及现代 JSON/UBJSON/ONNX 模型，加载时会根据文件内容自动识别格式。

### 现代 XGBoost API

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree/xgb"
)

func main() {
	model, err := xgb.Load("model.json") // 支持 .json、.ubj、.onnx
	if err != nil {
		panic(err)
	}

	input := []float32{1.0, 2.0, 3.0, 4.0}
	out := make([]float32, len(input)/model.NumFeatures())
	if err := model.Predict(input, len(out), model.NumFeatures(), out, xgb.PredictOptions{}); err != nil {
		panic(err)
	}
	fmt.Println(out)
}
```

线上单条（`rows=1`）推荐使用零分配入口 `PredictOne`：

```go
out := make([]float32, model.TransformedOutputGroups())
if err := model.PredictOne(input, out, xgb.PredictOptions{}); err != nil {
	panic(err)
}
```

`Predict` / `PredictRaw` 的每行输出形状：

| 模型 / objective | `Predict`（transformed） | `PredictRaw`（raw margin） |
|---|---:|---:|
| `binary:logistic` / `reg:logistic` | 1 个正类概率 | 1 个 margin |
| `multi:softprob` | `num_class` 个类别概率 | `num_class` 个 margin |
| `multi:softmax` | 1 个类别 id | `num_class` 个 margin |
| vector-leaf / 多目标回归（如 `reg:normal`、ONNX `TreeEnsembleRegressor`） | `num_targets` 个值 | `num_targets` 个值 |
| 其他恒等映射回归 / 排序 / ONNX NONE | 1 或 `num_targets` 个值 | 同左 |

常用 helper：`model.ValidateFeatureCount(cols)` 可在加载后立即校验特征列数；`model.OutputGroups()` 对应 raw 输出组数，`model.TransformedOutputGroups()` 对应 `Predict` 输出组数。

在线特征若用 `0` / `-1` 表示缺失，请在构造 dense 输入时显式转换为 `NaN`（推理内核只把 `NaN` 当作缺失；CSR 中未出现的列视为缺失）：

```go
input := make([]float32, rows*model.NumFeatures())
for r := 0; r < rows; r++ {
	for c := 0; c < model.NumFeatures(); c++ {
		v := rawFeature(r, c)
		if v == 0 || v == -1 { // 按业务约定选择缺失哨兵
			v = float32(math.NaN())
		}
		input[r*model.NumFeatures()+c] = v
	}
}
```

`xgb.Load` / `xgb.LoadReader` 当前会先读取完整模型字节再解析；大模型热更新时建议复用已读取的样本、使用 `LoadBytesWithOptions` 或避免并发重复读取。`LoadOptions.IgnoreBestIteration` 可让带 `best_iteration` 的原生模型默认使用全部迭代，便于与 ONNX 导出做影子对比；也可在单次调用上传 `PredictOptions{AllIterations: true}`。

`xgb.Model.Predict` 默认会应用模型目标函数转换（例如 `binary:logistic` 每行返回一个正类概率）。如果模型包含 `best_iteration` 属性，默认迭代范围为 `best_iteration+1`，与 XGBoost sklearn 封装行为一致。可以通过 `PredictOptions{AllIterations: true}` 或 `IterationEnd` 覆盖默认范围，通过 `PredictOptions{OutputMargin: true}` 获取原始 margin 分数。

### 模型探测、契约与快照

```go
// 无需试错即可判定模型是否可被 Boostree 服务。
report := xgb.ProbeFile("model.onnx")
if !report.Supported {
	log.Printf("unsupported: %s (hint: %s)", report.Reason, report.Hint)
}
for _, w := range report.Warnings {
	log.Println("warning:", w)
}

model, err := xgb.Load("model.onnx")
if err != nil {
	panic(err)
}

// 按显式输出契约分派，不再靠输出列数猜语义。
if model.OutputSpec().Kind == xgb.OutputPositiveProbability {
	p1 := make([]float32, model.OutputSpec().Groups)
	if err := model.PredictOne(features, p1, xgb.PredictOptions{}); err != nil {
		panic(err)
	}
}

// 校验线上特征契约（顺序、数量、缺失策略）。
if err := model.ValidateFeatureSchema(xgb.FeatureSchema{
	Names:         []string{"feature_0", "feature_1"},
	Types:         []string{"float", "float"},
	MissingPolicy: xgb.MissingNaNOnly, // 只有 NaN 是 missing；0 是真实值
}); err != nil {
	panic(err)
}

info := model.Info() // Format、Source、Features、Output、NumTrees、Attributes 等
_ = info
```

`OutputSpec.Kind` 取值为 `positive_probability`、`class_probabilities`、`class_id`、`regression`、`multi_target` 或 `raw_margin`（`binary:logitraw` 及无后处理的 ONNX 分类器）；`OutputSpec.Groups` 是 `Predict` 输出宽度，`OutputSpec.RawGroups` 是 `PredictRaw` 输出宽度。`ProbeReport.Warnings` 会提示 `best_iteration`、DART、`num_parallel_tree` 等可能导致原生与 ONNX 模型预测差异的因素。

### 并行、稀疏与 base_margin 预测

```go
// 并行 dense 批量预测（Workers=0 使用 256 行分块自动并行策略）。
err := model.PredictRaw(input, rows, cols, raw, xgb.PredictOptions{Workers: 4})

// CSR 稀疏预测：未出现的条目视为 missing（NaN）。
err = model.PredictCSR(indptr, indices, values, rows, cols, out, xgb.PredictOptions{})

// 逐样本初始 margin，覆盖模型 base_score。
err = model.Predict(input, rows, cols, out, xgb.PredictOptions{
	BaseMargin: make([]float32, rows),
})
```

### TreeSHAP 与特征重要性

TreeSHAP 与 gain/cover 型特征重要性需要模型保留每个节点的 `sum_hessian` 与 `loss_changes` 统计。默认加载不保留这些数据以维持低内存，需要时显式开启：

```go
model, err := xgb.LoadWithOptions("model.json", xgb.LoadOptions{KeepStats: true})
if err != nil {
	panic(err)
}

// 单输出布局：rows × (NumFeatures()+1)，最后一列为 bias。
contribs := make([]float32, rows*(model.NumFeatures()+1))
err = model.PredictContribs(input, rows, model.NumFeatures(), contribs, xgb.PredictOptions{})

// 每行 Quadrature TreeSHAP 交互矩阵：(NumFeatures()+1)^2。
width := model.NumFeatures() + 1
interactions := make([]float32, rows*width*width)
err = model.PredictInteractions(input, rows, model.NumFeatures(), interactions, xgb.PredictOptions{})

// 快速近似贡献（与 XGBoost approx_contribs 布局一致）。
approx := make([]float32, rows*width)
err = model.ApproxContribs(input, rows, model.NumFeatures(), approx, xgb.PredictOptions{})

// Weight 不需要统计；gain/cover 类型需要 KeepStats。
importance, err := model.FeatureImportance(xgb.ImportanceTotalGain)
```

对每一行、每个输出，`sum(contribs) + bias` 等于原始 margin；交互矩阵所有元素之和等于原始 margin。`ApproxContribs` 采用成本更低的 XGBoost `approx_contribs` 决策路径近似（沿路径差值累加后仍能叠加得到原始 margin）。`gblinear` 模型直接计算线性贡献，不需要训练统计。

### ONNX 模型加载

```go
model, err := xgb.LoadONNX("model.onnx")
if err != nil {
	panic(err)
}
```

对于由 XGBoost 二分类 logistic 模型转换得到的 ONNX `TreeEnsembleClassifier`，`model.Predict` 返回每行正类概率 `p1`，与常见 ONNX 推理结果中取 `[batch, 2]` 第二列的概率语义一致。`TreeEnsemble` 与 `TreeEnsembleRegressor` 返回每行 `n_targets` 个值；`aggregate_function` 支持 `SUM` / `AVERAGE`。`TreeEnsemble` 支持数值比较模式与 `BRANCH_MEMBER`（精确浮点集合成员判断）。支持 `*_as_tensor` 属性变体及 `Identity` / `Cast` / `ZipMap` / `Reshape` / `Flatten` / 单输入 `Concat` 包装节点（`ZipMap` 仍返回概率张量视图）。加载时也可直接使用 `xgb.Load` 或 `boostree.XGEnsembleFromFile` 自动识别 `.onnx`。

### DeepFM ONNX 推理

```go
package main

import (
	"fmt"

	"github.com/llgoer/boostree/deepfm"
)

func main() {
	model, err := deepfm.Load("deepfm.onnx", deepfm.LoadOptions{})
	if err != nil {
		panic(err)
	}

	// 输入按 model.Inputs() 顺序传入；两输入布局为 x_cat(int64) + x_num(float32)。
	// PredictOne 支持带 batch 的 [1, cols] 或不带 batch 的 [cols]。
	feeds := []deepfm.Tensor{
		deepfm.Int64Tensor([]int64{3, -1, 7}, 1, 3),
		deepfm.Float32Tensor([]float32{0.1, -0.2, 0.3}, 1, 3),
	}
	out := make([]float32, 1)
	if err := model.PredictOne(feeds, out, deepfm.PredictOptions{}); err != nil {
		panic(err)
	}

	// 可选 Platt 校准：OutputSpec 负责 logit→sigmoid→Platt，且各自只执行一次。
	outSpec := model.OutputSpec()
	if err := outSpec.CalibrateInPlace(out, &deepfm.PlattParams{A: 0.8, B: -0.3}); err != nil {
		panic(err)
	}
	fmt.Printf("prob: %f\n", out[0])
}
```

单输入导出（`input_features` float32 `[batch, fields+numerics]`）只需传入一个 `Float32Tensor`。`Predict` 用于批量推理（动态 batch 且图内无跨行依赖时可设 `PredictOptions.Workers` 按行并行，`0` 为自动策略），`PredictOne` 为单行零分配入口且始终串行。未知类别值以 `-1` 传入并在模型内 clamp；模型内数值标准化/PCA 与先验 logit 偏移与训练/导出脚本（`testscripts/deepfm_train_export.py`）一致。

模型契约：`model.InputSpec()` 返回输入布局（`two_input` / `single_input`）、输入名与静态宽度；`model.ValidateFeatureLayout(fields, numerics)` 在线上特征配置与模型不匹配时尽早报错（单输入模型需满足 `fields+numerics` 等于展平宽度）。`model.OutputSpec()` 会根据图输出生产者识别 `probability`（输出由 `Sigmoid` 产生，可穿透 `Identity`/`Cast`/`Reshape`/`Squeeze`/`Unsqueeze`/`Flatten`/`Dropout`）或 `logit`；`OutputSpec.CalibrateInPlace` 只执行一次概率化与可选 `PlattParams` 校准（`ValidatePlatt` 校验参数有限性）。

### 热更新、导出、量化与诊断

```go
// 热更新：预测始终读取单个不可变快照；加载失败保留旧模型并记录 LastError。
// ReloadWithVersion 可透传调用方版本号（如 .version 内容）。
rm, err := xgb.NewReloadable("model.json", xgb.LoadOptions{})
if err != nil {
	panic(err)
}
snap, err := rm.ReloadWithVersion("model-v2.json", "20261225-01")
if err != nil {
	// 继续使用旧模型；rm.LastError() 给出失败原因
	log.Printf("reload failed: %v", err)
}
out := make([]float32, rm.TransformedOutputGroups())
_ = rm.PredictOne(input, out, xgb.PredictOptions{})
cur := rm.Snapshot() // cur.Model、cur.Info、cur.Source、cur.Version、cur.LoadedAt、cur.LastError
_ = snap
_ = cur

// 导出：XGBoost 3.x JSON 或 ONNX 树集成（标量数值树）。
if err := model.ExportXGBoostJSONFile("model.out.json"); err != nil {
	panic(err)
}
if err := model.ExportONNXFile("model.onnx"); err != nil {
	panic(err)
}

// 阈值量化 + parity 门禁（叶子不变；类别/EQ/NE 节点跳过）。
qm, err := model.QuantizeThresholds(127)
if err == nil {
	gate := xgb.StrictQuantizeGate()
	res, _ := xgb.CheckQuantizedParityWithGate(model, qm, input, rows, cols, xgb.PredictOptions{}, gate)
	if !res.Pass(gate) {
		// 拒绝量化模型
	}
}

// profiling 与调试。
prof, _ := model.ProfileDense(input, rows, cols, out, xgb.PredictOptions{})
ws, _ := model.ProfileWalk(input, xgb.PredictOptions{})
fmt.Println(prof.AvgStepsPerTree, ws.Steps)
fmt.Print(model.DumpText())
dot := model.DumpDOT()
ev, _ := model.ExpectedValue() // 需要 LoadOptions{KeepStats: true}
```

`xgb.Load*` 失败返回 `*xgb.LoadError`（可用 `errors.As` 取出），包含 `Format`、`Level`、`Op`、`Path` 与可操作的 `Hint`；`xgb.SupportTable()` 列出格式支持等级。`model.TreeStats()` 提供 `cmd/xgb-inspect` 使用的树深度/节点/叶子统计。

带标签的模型对比（配对 Bootstrap）：

```sh
go run ./cmd/compare -models base.json,candidate.json -data eval.csv -metric logloss -bootstrap 200
```

`cmd/compare` 接受稠密 CSV/TSV（数值特征 + 数值标签列，默认最后一列，可用 `-label-col` 覆盖），输出指标值以及 Bootstrap 均值差、95% CI、胜率与 p 值（`-json` 输出机器可读结果）。

## 文档

文档托管在 godoc（[链接](https://godoc.org/github.com/llgoer/boostree)）。更多示例位于 [ensemble_test.go](ensemble_test.go)、`xgb/model_test.go` 与 `deepfm/deepfm_test.go`。

DeepFM 测试脚本（不依赖原项目配置或外部服务）：
- `python testscripts/deepfm_train_export.py`：在合成数据上训练小型 DeepFM，导出两输入/单输入 ONNX 并与 ONNX Runtime 校验。
- `python testscripts/deepfm_smoke_test.py`：端到端比对 Go `deepfm` 包（批量、`PredictOne`、Platt）与 ONNX Runtime。
- `python deepfm/testdata/gen_fixtures.py`：重新生成 Go 测试 fixture 与黄金输出。
- `python deepfm/testdata/gen_extra_ops.py`：重新生成扩展算子 fixture（`extra_*.onnx`、`extra_ops.json`）与 ONNX Runtime 黄金输出。

命令行工具：
- `go run ./cmd/xgb-inspect [-json] [-per-tree] [-importance weight|total_gain|gain|total_cover|cover] [-keep-stats] model.{json,ubj,onnx}`：检查模型格式、元信息、`best_iteration`、输出/特征契约、warnings、树深度/节点/叶子统计、特征重要性与支持状态（支持判定来自 `xgb.ProbeBytesWithOptions`）。
- `go run ./cmd/compare -models M1,M2[,...] -data eval.csv [-metric auc|logloss|rmse|mae|accuracy|mlogloss|brier] [-bootstrap 200] [-json]`：带标签评测与配对 Bootstrap 对比。
- `go run ./cmd/verify -model model.onnx -data features.tsv -ref reference.txt [-raw] [-tol 1e-5]`：与 ONNX Runtime / Python 参考结果比对预测。
- `go run ./cmd/xgb-convert -in model.onnx -out model.xgb.json -verify -data golden.tsv`：在 ONNX 树集成与 XGBoost JSON 之间互转（`-to xgbjson|onnx`，默认按 `-out` 后缀推断），并在样本数据上校验预测一致性。

## 兼容性

旧版本兼容性结果记录在 [compatibility.md](compatibility.md)。完整支持矩阵、ONNX 支持项与跨格式语义差异见 [docs/compatibility-matrix.md](docs/compatibility-matrix.md)。
API 变更与向后兼容说明见 [NOTES.md](NOTES.md)。

现代 XGBoost 语义与 XGBoost 3.x 对齐，包括：`base_score` 的 margin 转换、数值分裂严格 `<`、缺失值路由、类别分裂决策、`iteration_indptr` 处理以及目标函数转换。

**跨格式注意**：同一训练模型分别加载原生 JSON/UBJSON 与 ONNX 时，默认迭代范围可能不同（原生模型可能默认 `best_iteration+1`，ONNX 通常没有该属性而使用全部迭代）；`base_score` 在 XGBoost 1.x 与 2.x/3.x 中的存储口径、DART / `num_parallel_tree` 在 ONNX 中的表示也可能不同。做影子对比时请显式使用 `PredictOptions{AllIterations: true}` / `IterationEnd`，或在加载原生模型时设置 `LoadOptions.IgnoreBestIteration: true`。

## 性能基准

以下为原项目历史基准数据，供参考。测试批量为约 1000 行，硬件为 2017 款 MacBook Pro。C API 实现通过 Python 绑定调用；Go 基准使用 `go test -bench`。更多说明见 [benchmark](benchmark) 与 [testdata/README.md](testdata/README.md)。

单线程：

| 测试场景 | 特征数 | 树数量 | 批量 | C API | Boostree |
|-----------|----------|-------|------------|-------|-----------|
| LightGBM MS LTR | 137 | 500 | 1000 | 49ms | 51ms |
| LightGBM Higgs | 28 | 500 | 1000 | 50ms | 50ms |
| LightGBM KDD Cup 99* | 41 | 1200 | 1000 | 70ms | 85ms |
| XGBoost Higgs | 28 | 500 | 1000 | 44ms | 50ms |

4 线程：

| 测试场景 | 特征数 | 树数量 | 批量 | C API | Boostree |
|-----------|----------|-------|------------|-------|-----------|
| LightGBM MS LTR | 137 | 500 | 1000 | 14ms | 14ms |
| LightGBM Higgs | 28 | 500 | 1000 | 14ms | 14ms |
| LightGBM KDD Cup 99* | 41 | 1200 | 1000 | 19ms | 24ms |
| XGBoost Higgs | 28 | 500 | 1000 | ? | 14ms |

## 限制说明

- LightGBM 转换函数覆盖 LightGBM 4.7.0 全部 objective 的输出语义：
  - 回归类：`regression`、`regression_l1`、`huber`、`fair`、`poisson`、`quantile`、`mape`、`gamma`、`tweedie`（支持 `sqrt` 标志与指数 link）；
  - 分类类：`binary`（`sigmoid` 参数）、`multiclass`/`softmax`、`multiclassova`/`ova`（`num_class`、`sigmoid`）；
  - 交叉熵：`cross_entropy`/`xentropy`、`cross_entropy_lambda`/`xentlambda`；
  - 排序与自定义：`lambdarank`、`rank_xendcg`、`custom` 输出 raw score；
  - `average_output`（随机森林）与 `loadTransformation=false` 时始终输出 raw score。完整清单见 `docs/LightGBM-4.7.0-transform-support-design.md`。
- `PredictContribs`/`PredictInteractions` 采用 XGBoost 3.5 的 `QuadratureTreeSHAP`（8 点 Gauss-Legendre 积分，路径上不超过 16 个不同特征时精确），支持标量树、多分类、DART 与 vector-leaf（多目标）树。`ApproxContribs` 仍只支持标量树，与 XGBoost 3.5 对多目标树拒绝近似贡献的行为一致。
- `PredictContribs`/`PredictInteractions` 与 gain/cover 重要性需要 `LoadOptions{KeepStats: true}`；默认预测加载保持低内存，仅在需要时解码 `sum_hessian`/`loss_changes`（以及非 vector 树的 `base_weights`）。
- 旧版 XGBoost 的多输入多输出及多线程预测具有与原实现相同的限制。
- 非 `NaN` 的缺失值哨兵需要调用方在预测前转换为 `NaN`。
- ONNX 导入支持单个 `TreeEnsemble`、`TreeEnsembleClassifier` 或 `TreeEnsembleRegressor` 节点。数值模式 `LEAF` / `BRANCH_LT` / `BRANCH_LEQ` / `BRANCH_GT` / `BRANCH_GTE` / `BRANCH_EQ` / `BRANCH_NEQ` 及 `TreeEnsemble` 的 `BRANCH_MEMBER` 均受支持；`post_transform` 支持 `NONE` / `LOGISTIC` / `SOFTMAX`（`TreeEnsemble` 整数编码与 ONNX Runtime 一致：`1=LOGISTIC`、`2=SOFTMAX`）；`aggregate_function` 支持 `SUM` / `AVERAGE`（`MIN` / `MAX` 会被拒绝）。支持 `*_as_tensor` 属性变体以及 `Identity` / `Cast` / `ZipMap` / 单输入 `Concat` 包装节点；多输入 `Concat`、未知包装节点、未知节点模式、`MIN`/`MAX` 聚合与 `PROBIT` / `SOFTMAX_ZERO` 后处理会被拒绝，并在错误中给出具体 `op_type` / 节点名 / 属性名。
- 跨格式默认行为差异：原生 XGBoost JSON/UBJSON 若含 `best_iteration` 默认使用 `best_iteration+1`；ONNX 通常没有该属性，默认使用全部迭代。用 `LoadOptions.IgnoreBestIteration` 或 `PredictOptions.AllIterations` / `IterationEnd` 固定行为。`base_score` 在 XGBoost 1.x 与 2.x/3.x 中的口径、DART / `num_parallel_tree` 在 ONNX 中的表示差异见 `docs/compatibility-matrix.md`。
- ONNX 模型不包含训练统计，因此 TreeSHAP 与 gain/cover 重要性会返回错误（Weight 重要性仍可用）。
- 含类别分裂、非 `<` 的 ONNX 比较算子或不支持阈值的树会从紧凑锁步内核回退到标量遍历，结果保持一致。
- `FeatureImportance` 汇总所有已加载树的节点统计，不乘 DART 树权重，与 sequoia-boost 统计方式一致。
- CSR 输入要求 `indptr` 从 0 开始、单调不减，且 `indptr[rows] == len(values)`；重复列以首次出现为准。
- scikit-learn 模型要求类别特征为数值（字符串/对象类别会被拒绝）；自定义 `init_` 预测器、自定义 loss、Pipeline 以及任意 Python 预处理器不支持，会返回明确错误。类别推理使用 pickle 中的 `OrdinalEncoder` 类别表。
- DeepFM 推理支持图内算子限定在文档所列子集的 ONNX 模型：`Gather`/`GatherElements`、`Concat`、`Reshape`/`Shape`/`Slice`/`Squeeze`/`Unsqueeze`/`Flatten`/`Transpose`/`Expand`/`Tile`、`Split`、逐元素 `Add`/`Sub`/`Mul`/`Div`/`Pow`/`Min`/`Max`、`Clip`、`ReduceSum`/`ReduceMean`、`Softmax`/`LogSoftmax`、`MatMul`、`Gemm`、推理态 `BatchNormalization`/`Dropout`、`Relu`/`Sigmoid`/`Tanh`/`LeakyRelu`/`Gelu`/`Erf`/`HardSwish`/`Swish`/`Mish`/`Softplus`、`LayerNormalization`、`Identity`/`Cast`/`Constant`。模型必须恰好有一个 float32 输出。训练态 `BatchNormalization`/`Dropout`、控制流、自定义 domain、external data、`Where`、`ConstantOfShape`、`ReduceProd`/`ReduceMax`/`ReduceMin` 会被拒绝并报出具体节点名。`.pt` checkpoint 不能直接加载，需先导出 ONNX。Platt 参数不在 ONNX 图内，需通过 `deepfm.ApplyPlatt`、`deepfm.PlattParams` 或 `OutputSpec.CalibrateInPlace` 后处理。
- `xgb.LoadError` 与支持等级作用于 `xgb` 包（根包对现代 JSON/UBJSON/ONNX 路径透传 `*xgb.LoadError`；旧版二进制错误仍为普通 error）。
- 导出边界：`ExportONNX` 支持恒等/`binary:logitraw`、logistic（`binary:logistic` / `reg:logistic`）与 softmax 目标的标量数值树；拒绝 gblinear、vector-leaf、类别/成员分裂以及 exponential、hinge、squaredlog1p、quantile/expectile 等非线性目标。`ExportXGBoostJSON` 拒绝 vector-leaf、`split_type=2` 成员集合以及 `<`/`<=` 之外的比较算子（`<=` 阈值会经 nextafter 改写为严格 `<`）。
- 阈值量化按特征把数值阈值舍入到 `levels+1` 个仿射级别并以反量化 float32 存储；叶子值不变，类别/EQ/NE 节点跳过。当前紧凑 arena 布局下该功能不会降低内存占用，请用 parity 门禁验证精度影响。
- `cmd/compare` 当前支持单输出指标 `auc`/`logloss`/`rmse`/`mae`/`brier`、多分类 `mlogloss`/`accuracy` 以及二分类 `accuracy`；拒绝回归 `accuracy` 与多输出回归指标。

## 联系方式

64703666(at)qq.com
