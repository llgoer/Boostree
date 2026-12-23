# Boostree

**一个用于梯度提升决策树的高性能纯Go推理引擎**

[![GoDoc](https://godoc.org/github.com/llgoer/boostree?status.png)](https://godoc.org/github.com/llgoer/boostree)
[![Go Report Card](https://goreportcard.com/badge/github.com/llgoer/boostree)](https://goreportcard.com/report/github.com/llgoer/boostree)

![Logo](logo.png)

[English](README.md) | 简体中文

## 简介

Boostree 是一个用于梯度提升决策树（GBDT）的高性能纯 Go 推理引擎。它使 Go 程序可以直接加载并运行主流框架训练出的模型，无需 C API 绑定或动态链接库。

本仓库提供两套 API：

- 根包 `boostree`：保留长期使用的统一 `Ensemble` API，支持 LightGBM、旧版 XGBoost 二进制模型、scikit-learn pickle 模型以及现代 XGBoost 模型。加载函数会自动识别 XGBoost JSON/UBJSON/ONNX 格式。
- `xgb` 包：面向现代 XGBoost 模型的独立 `float32` 原生推理运行时，支持 XGBoost 1.6+/2.x/3.x 的 JSON、UBJSON 以及 `TreeEnsembleClassifier` ONNX 模型。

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
- ONNX 旧模型导入（`xgb` 包及根包自动识别）：
  - 支持 `OnnxMLTools` / XGBoost 导出的 `TreeEnsembleClassifier` 模型
  - 支持二分类 logistic 与多分类 softmax
  - 支持 `LEAF`、`BRANCH_LT`、`BRANCH_LEQ`、`BRANCH_GT`、`BRANCH_GTE`、`BRANCH_EQ`、`BRANCH_NEQ` 节点及缺失值分支跟踪；未知节点模式会在构建树之前明确拒绝
  - 纯 Go 解析 protobuf，不依赖 ONNX Runtime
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

`xgb.Model.Predict` 默认会应用模型目标函数转换（例如 `binary:logistic` 每行返回一个正类概率）。如果模型包含 `best_iteration` 属性，默认迭代范围为 `best_iteration+1`，与 XGBoost sklearn 封装行为一致。可以通过 `PredictOptions{AllIterations: true}` 或 `IterationEnd` 覆盖默认范围，通过 `PredictOptions{OutputMargin: true}` 获取原始 margin 分数。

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

对于由 XGBoost 二分类 logistic 模型转换得到的 ONNX `TreeEnsembleClassifier`，`model.Predict` 返回每行正类概率 `p1`，与常见 ONNX 推理结果中取 `[batch, 2]` 第二列的概率语义一致。加载时也可直接使用 `xgb.Load` 或 `boostree.XGEnsembleFromFile` 自动识别 `.onnx`。

## 文档

文档托管在 godoc（[链接](https://godoc.org/github.com/llgoer/boostree)）。更多示例位于 [ensemble_test.go](ensemble_test.go) 和 `xgb/model_test.go`。

## 兼容性

旧版本兼容性结果记录在 [compatibility.md](compatibility.md)。
API 变更与向后兼容说明见 [NOTES.md](NOTES.md)。

现代 XGBoost 语义与 `docs/xgboost` 下的 XGBoost 3.x 源码对齐，包括：`base_score` 的 margin 转换、数值分裂严格 `<`、缺失值路由、类别分裂决策、`iteration_indptr` 处理以及目标函数转换。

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
- ONNX 导入目前仅支持单个 `TreeEnsembleClassifier` 节点，节点模式支持 `LEAF` / `BRANCH_LT` / `BRANCH_LEQ` / `BRANCH_GT` / `BRANCH_GTE` / `BRANCH_EQ` / `BRANCH_NEQ`，后处理为 `LOGISTIC` / `SOFTMAX` / `NONE`。基于 tensor 的属性变体（`*_as_tensor`）与未知节点模式会被拒绝；新模型建议优先使用原生 XGBoost JSON/UBJSON。
- ONNX 模型不包含训练统计，因此 TreeSHAP 与 gain/cover 重要性会返回错误（Weight 重要性仍可用）。
- 含类别分裂、非 `<` 的 ONNX 比较算子或不支持阈值的树会从紧凑锁步内核回退到标量遍历，结果保持一致。
- `FeatureImportance` 汇总所有已加载树的节点统计，不乘 DART 树权重，与 sequoia-boost 统计方式一致。
- CSR 输入要求 `indptr` 从 0 开始、单调不减，且 `indptr[rows] == len(values)`；重复列以首次出现为准。
- scikit-learn 模型要求类别特征为数值（字符串/对象类别会被拒绝）；自定义 `init_` 预测器、自定义 loss、Pipeline 以及任意 Python 预处理器不支持，会返回明确错误。类别推理使用 pickle 中的 `OrdinalEncoder` 类别表。
