# 更新记录

[English](CHANGELOG.md) | 简体中文

本文件记录 Boostree 的所有重要变更。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)，版本号遵循
[Semantic Versioning](https://semver.org/)。

## Unreleased

### 新增

- 模型探测、显式契约与快照可观测（`xgb`）：
  - 新增 `xgb.ProbeFile` / `ProbeBytes` / `ProbeBytesWithOptions`，返回 `ProbeReport`（格式、支持等级、元信息、输出/特征契约、`Warnings`、可操作的 `Reason`/`Hint`），无需试错加载。
  - 新增 `Model.OutputSpec()`（`OutputKind`：`positive_probability`、`class_probabilities`、`class_id`、`regression`、`multi_target`、`raw_margin`）与 `Model.FeatureSpec()`；保留 ONNX 分类器 `classlabels_int64s` 为 `ClassLabels`。
  - 新增 `FeatureSchema` / `Model.ValidateFeatureSchema` 与 `MissingPolicy=nan_only`（只有 NaN 是 missing，数值 0 仍为真实值）；加载期校验特征名/类型数量与顺序。
  - 新增 `Model.Info()`（`ModelInfo`）、`Model.Format()`、`Model.Source()` 与 `Model.Name()`；加载器记录格式与来源路径。
  - `Reloadable` 新增 `Snapshot()` / `LastError()` / `Info()` / `OutputSpec()` / `FeatureSpec()` / `ValidateFeatureSchema`，以及 `ReloadWithVersion` / `ReloadBytesWithVersion`，记录来源、版本与加载时间；失败保留旧快照并记录错误。
  - `PredictOne` / `Predict` 对小规模多分类模型（`multi:softmax`）复用池化 raw-margin 缓冲，预热后单行多分类推理保持 0 allocs/op。
  - ONNX 树模型导入额外支持 `Reshape` / `Flatten` 透传包装节点（保持行主序特征顺序）。
  - `cmd/xgb-inspect` 的支持判定与契约字段改为基于 `ProbeReport`，JSON 输出新增 `output`、`features` 与 `warnings`。
  - 新增 `cmd/xgb-convert`，支持 ONNX ↔ XGBoost JSON 转换（`-to xgbjson|onnx`）与 `-verify -data` 一致性校验；输入解析抽到 `internal/predinput`。
- DeepFM 契约（`deepfm`）：
  - 新增 `Model.InputSpec()`（`InputLayout`：`two_input` / `single_input`，输入名与静态宽度）与 `Model.ValidateFeatureLayout(fields, numerics)`。
  - 新增 `Model.OutputSpec()`（`DeepFMOutputKind`：`probability` / `logit`，通过追踪图输出生产者并穿透无状态包装节点识别）、`PlattParams`、`ValidatePlatt` 与 `OutputSpec.CalibrateInPlace`，保证 sigmoid（如为 logit 模型）与 Platt 校准各只执行一次。
- DeepFM 推理性能与算子覆盖：
  - `internal/onnxrt` 改为基于池化 `workspace` 执行（float32/int64/int32 数据与 int 元数据的 bump arena、可复用张量头、按次复用的 slot/输入/输出切片），并在加载期折叠常量 `BatchNormalization` 的 scale/offset；`deepfm.PredictOne`/`Predict` 复用输入编码 scratch，`PredictInto` 避免返回 shape 的分配。
  - DeepFM fixture 上 `PredictOne`/`Predict` 预热后为 `0 B/op、0 allocs/op`（原来是 ~10 KB、293 allocs/op）；参考机器上 `PredictOne` 延迟由 ~32 µs 降至 ~6–8 µs（并发单行 ~2.6–3.3 µs，8 行批量 ~18 µs）。
  - 进一步热路径优化：预编译 step 属性（不再每次查属性 map）、为 `transB=1` 常量 Gemm 权重加载期预转置、复用张量形状/元素数缓存、未清零张量分配、逐元素标量/同形/行向量快路径（含 2 次幂 `x*x` 精确处理）、2D `MatMul` k-major 累加、末轴 `Slice` 连续拷贝与连续轴 `ReduceSum`/`ReduceMean`。
  - 并行分块任务/结果池化：64 行 `Workers=4` 批量推理由 808 B/op、15 allocs/op 降至 64 B/op、4 allocs/op。
  - 新增常见 DeepFM/神经算子：`Softmax`、`LogSoftmax`、`Min`、`Max`、`Expand`、`Tile`、`Split`（split sizes 输入/属性/`num_outputs`）、`GatherElements`、`LayerNormalization`（1 或 3 输出）、`Gelu`（`none`/`tanh`）、`Erf`、`HardSwish`、`Swish`、`Mish`、`Softplus`；新增 fixture 与 ORT 黄金输出位于 `deepfm/testdata/extra_*`（`gen_extra_ops.py`）。
- ONNX 支持扩展：
  - 新增 `TreeEnsemble`（ai.onnx.ml opset 5），支持数值比较模式、基于精确浮点 `membership_values` 的 `BRANCH_MEMBER`、缺失值路由、`SUM` / `AVERAGE` 聚合、多目标输出与后处理。
  - 新增 `TreeEnsembleRegressor`，支持单输出、多输出（多 target / vector-leaf）及 `SUM` / `AVERAGE` 聚合。
  - 分类器与回归器支持 `*_as_tensor` 属性变体（`nodes_values_as_tensor`、`target_weights_as_tensor`、`class_weights_as_tensor`、`base_values_as_tensor`）。
  - 支持 `Identity` / `Cast` / `ZipMap` 与单输入 `Concat` 无状态包装节点；不支持的包装节点报错包含具体 `op_type` 和节点名。
  - `BRANCH_NEQ` 的 NaN 路由与 ONNX Runtime 一致；不支持的节点/属性与多输入 `Concat` 等错误会带上节点与属性信息。
- DeepFM ONNX 神经图推理（`deepfm` 包 + `internal/onnxproto` / `internal/onnxrt`）：
  - 纯 Go ONNX 子集执行器，支持 `Gather`、`Concat`、`Reshape`/`Shape`/`Slice`/`Squeeze`/`Unsqueeze`/`Flatten`/`Transpose`、逐元素 `Add`/`Sub`/`Mul`/`Div`/`Pow`、`Clip`、`ReduceSum`/`ReduceMean`、`MatMul`、`Gemm`、推理态 `BatchNormalization`/`Dropout`、`Relu`/`Sigmoid`/`Tanh`/`LeakyRelu`、`Identity`/`Cast`/`Constant`。
  - 提供 `deepfm.Load` / `LoadBytes` / `LoadReader`、`Info` / `Inputs` / `Outputs`、`ValidateInputs`、`OutputShape`、`Predict` 与单行 `PredictOne`；支持两输入（`x_cat` + `x_num`）与单输入 DeepFM 布局、动态 batch、`ApplyPlatt` / `ApplyPlattInPlace` 后处理 helper。
  - 生成黄金 fixture 并与 ONNX Runtime 对齐（容差 `1e-4`）；新增基准测试与并发推理测试。
  - 加载期图化简：消除 `Identity` 别名、折叠常量 `BatchNormalization` 参数、融合 `Gemm → BatchNormalization → 激活` 链，并对完全覆写的输出使用未清零张量分配。
  - 批量 `Predict` 支持 `PredictOptions.Workers` 按行并行（`0` 自动，仅动态 batch 且行间无耦合的计算图在 batch ≥ 32 时启用；静态分析器拒绝 batch 轴归约/混合并回退串行；`PredictOne` 与固定 batch 模型始终串行；池化分块任务/结果使稳态开销保持 4 allocs/op）。
  - 独立测试脚本：`testscripts/deepfm_train_export.py`（合成数据训练、导出两输入/单输入 ONNX 并做 ONNX Runtime 校验）与 `testscripts/deepfm_smoke_test.py`（Go `deepfm` 与 ONNX Runtime 端到端一致性）；`deepfm/testdata/gen_fixtures.py` 复用该独立导出脚本。
- 加固 scikit-learn 预处理：不支持的 `ColumnTransformer` transformer（如 `StandardScaler`、`np.log1p`）现在会明确报错，不再当作透传；修复 `ColumnTransformer.transformers_` 依赖的 pickle 协议 4 list memo 更新。
- 现代 XGBoost API：
  - 新增单行零分配入口 `PredictOne`。
  - 新增 `ValidateFeatureCount` 特征列数早校验 helper。
  - 新增 `LoadOptions.IgnoreBestIteration`，用于与 ONNX 影子对比时固定默认全迭代行为。
  - 新增 `rows=1` 单线程/并行 `-benchmem` benchmark。
- 部署、导出、诊断与工具：
  - 新增可操作的 `xgb.LoadError`（格式、支持等级、`hint:` 提示）与 `xgb.SupportTable()`；旧版 `xgbin` 解析增加字符串/切片长度上限、分块读取与树/节点数校验。
  - 新增 `xgb.Reloadable` 热更新容器（原子快照切换、加载失败保留旧模型、并发预测安全）。
  - 新增 `Model.ExportXGBoostJSON[File]`（XGBoost 3.x JSON、BFS 节点布局、DART 权重、base_score 逆变换、类别分裂）与 `Model.ExportONNX[File]`（TreeEnsembleRegressor / TreeEnsembleClassifier，支持 logistic/softmax/恒等目标，已用 ONNX Runtime 校验）。
  - 新增 `Model.QuantizeThresholds` 按特征 int8 仿射阈值量化，以及 `QuantizeGate` / `CheckQuantizedParity[WithGate]` 与 `Model.QuantizationInfo()`。
  - 新增 profiling 与内省：`ProfileWalk`、`ProfileDense`、`TreeStats`、`DumpText`、`DumpDOT`、`FeatureImportanceNamed`、`ExpectedValue`。
  - ONNX 分类器加载同时兼容 class-id 0 与 class-id 1 的二分类 LOGISTIC 布局。
- 命令行工具：
  - `cmd/xgb-inspect`：支持 `-json`、`-per-tree`、树深度/节点/叶子统计、base score、并行/DART 元信息与 `-importance`。
  - `cmd/compare`：带标签 CSV/TSV 多模型评测，支持 `auc`/`logloss`/`rmse`/`mae`/`accuracy`/`mlogloss`/`brier`，输出配对 Bootstrap 均值差、95% CI、胜率与 p 值（`-json`）。
- 新增集中式兼容性文档 `docs/compatibility-matrix.md`，包含 ONNX 支持项与跨格式语义差异。
- 扩展 GitHub Actions CI：Linux/Windows/macOS 多 Go 版本矩阵、race、定时深度 fuzz 以及 WASM 构建与体积门禁。

### 文档
- 更新 README 中现代 XGBoost 输出形状、缺失值哨兵转换示例、`LoadReader` 内存说明。
- 更新 README 与兼容性矩阵中的 ONNX `TreeEnsemble`、`*_as_tensor` 属性支持及 `post_transform` / 成员集合语义。
- 补充原生 XGBoost 与 ONNX 在默认迭代范围、`base_score`、DART / `num_parallel_tree` 上的差异说明。
- 更新 README 与兼容性矩阵中的 DeepFM 支持、使用示例、限制说明与神经 ONNX 子集说明。
- 移除 README 兼容性说明中已不存在的 `docs/xgboost` 源码路径引用。
- README 补充热更新、导出、量化、诊断、`cmd/compare` 以及新的错误/支持模型说明。

## v20261224

### 新增

- 完整支持 scikit-learn 1.10.0 推理：
  - 支持 pickle 协议 0、4、5，兼容 NumPy 2.x 模块路径与结构化 dtype 解析（包括旧 56 字节和新 96 字节树节点布局）。
  - 支持现代 `GradientBoostingClassifier` / `GradientBoostingRegressor`：`DummyClassifier` / `DummyRegressor` / `"zero"` 初始化、loss/link 转换、early stopping 实际模型形状、缺失值与 `float32` 输入语义。
  - 支持 `DecisionTree*`、`ExtraTree*`、`RandomForest*`、`ExtraTrees*`，包括 scikit-learn 1.10 类别 bitset/hash 分裂与 OrdinalEncoder 类别预处理。
  - 支持 `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`：类别特征、缺失值路由、baseline 预测与 link 转换。
  - 新增 `SKLoadOptions` / `SKEnsembleFrom*WithOptions`，以及基于 scikit-learn 1.10.0 和 NumPy 2.5.5 生成的 protocol 0/4/5 兼容性测试数据。
  - 优化 scikit-learn 推理性能：24 字节紧凑树节点、预缩放叶子值、无 NaN/float32 快速路径、行缓冲区池化、单输出快速路径，以及低分配的 pickle/dtype 解码。

## v20261223

### 变更

- 项目更名为 **Boostree**：一个用于梯度提升决策树的高性能纯 Go 推理引擎。
- Go 模块路径更名为 `github.com/llgoer/boostree`，根包名改为 `boostree`。
- 基于 `go-xgboost` 重写本仓库，保留统一的 `Ensemble` API，并将 Go 版本升级至 1.21。
- 使用 `ensemble.go` / `ensemble_test.go` 替换旧的 `leaves.go` / `leaves_test.go` 入口文件。
- 更新 `README.md`，新增 `README_CN.md`，并刷新包文档与示例中的项目名称和模块路径。

### 新增

- 面向 XGBoost 1.6+/2.x/3.x 的现代 `xgb` 推理运行时：
  - 支持原生 JSON 与 UBJSON 模型格式，包括裸 `NaN`、`Infinity`、`-Infinity` 数值字面量。
  - 与 XGBoost 3.x 对齐的 `float32` 预测语义。
  - 支持 `base_score` 的 margin 转换（`ProbToMargin`）与目标函数转换。
  - 支持迭代范围控制，包括 `best_iteration` 截断、`iteration_indptr`、`tree_info` 与 `num_parallel_tree`。
  - 支持数值分裂、类别分裂及缺失值分裂，数值比较使用严格 `<`。
  - 支持 vector-leaf 多目标树、DART `weight_drop` 与 `gblinear` 模型。
  - 支持目标函数：`binary:logistic`、`reg:logistic`、`binary:logitraw`、`multi:softprob`、`multi:softmax`、`count:poisson`、`reg:gamma`、`reg:tweedie`、`reg:squaredlog1perror`、`binary:hinge`、`survival:aft`、`survival:cox`、`reg:normal`、`reg:quantileerror` 与 `reg:expectileerror`。
  - 紧凑 BFS arena 布局、无分支分裂 key 比较与锁步遍历；类别分裂/超深树自动回退标量遍历。
  - 可复用的进程级 worker pool，以及基于 256 行分块的 `PredictOptions.Workers` 并行预测。
  - 支持 dense、CSR 稀疏预测与逐样本 `BaseMargin`（`PredictCSR`、`PredictRawCSR`）。
  - 支持 TreeSHAP（`PredictContribs`、`PredictInteractions`）、近似贡献（`ApproxContribs`）与特征重要性（`Weight`、`TotalGain`、`Gain`、`TotalCover`、`Cover`），统计信息通过 `LoadOptions{KeepStats: true}` 按需加载。
- 支持纯 Go 导入 ONNX `TreeEnsembleClassifier` 模型，覆盖二分类 logistic 与多分类 softmax，并支持缺失值分支跟踪。
- 统一模型加载函数（`XGEnsembleFromFile` 等）自动识别现代 XGBoost JSON/UBJSON/ONNX 模型。
- LightGBM 4.x 支持：
  - 支持 `text` 与 `JSON` 模型格式，兼容版本 `v2`、`v3`、`v4`。
  - 支持 `gbdt`、`rf`、`dart` 与线性树（`is_linear=1`）。
  - 扩展目标函数与转换：`regression`（含 `sqrt`）、`regression_l1`、`huber`、`fair`、`mape`、`quantile`、`poisson`、`gamma`、`tweedie`、`binary`、`multiclass`、`multiclassova`、`cross_entropy`、`cross_entropy_lambda`、`lambdarank`、`rank_xendcg`、`custom` 及 LightGBM 别名。
- 新增 property 测试、fuzz 测试、benchmark、XGBoost 2.1 兼容测试数据、LightGBM 4.x 测试数据以及 ONNX 测试模型。
- 在 `docs/` 下新增 XGBoost 算法通俗讲解文档。
- 在 `LICENSE.md` 中增加 `llgoer` 的版权声明。

### 移除

- 移除已被替代的 `leaves.go` 与 `leaves_test.go`。
