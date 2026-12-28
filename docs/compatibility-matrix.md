# Boostree 兼容性矩阵与跨格式说明

本文档汇总 Boostree 对 XGBoost、LightGBM、scikit-learn 与 ONNX 的支持范围、已知限制，以及同一模型在不同格式间加载时的语义差异。

## 1. 快速总览

| 生态 | 入口 | 模型/格式 | 主要能力 | 主要限制 |
|---|---|---|---|---|
| XGBoost 原生 | `xgb.Load` / `xgb.LoadBytes` / `xgb.LoadReader`，根包 `XGEnsembleFromFile` | JSON、UBJSON（XGBoost 1.6+ / 2.x / 3.x） | gbtree、dart、gblinear；多分类、vector-leaf 多目标、类别分裂、缺失值、迭代范围、TreeSHAP / FeatureImportance | 不支持旧版 XGBoost 二进制（由根包 legacy 路径处理）；自定义 objective 不支持 |
| ONNX | `xgb.LoadONNX` / `xgb.LoadONNXBytes`，`xgb.Load` / 根包自动识别 | ONNX `ai.onnx.ml` `TreeEnsemble`、`TreeEnsembleClassifier`、`TreeEnsembleRegressor` | 二分类、多分类、回归、多输出（vector-leaf / 多 target）、数值/类别/成员集合节点、缺失值路由、常见后处理、无状态包装节点、`*_as_tensor` 属性 | 见第 5 节；无训练统计，因此 TreeSHAP / gain / cover 不可用 |
| DeepFM（ONNX 神经图） | `deepfm.Load` / `LoadBytes` / `LoadReader` | 标准 ONNX 默认域子集（opset 17 验证） | 两输入 `x_cat + x_num` 与单输入 `input_features`；动态 batch；模型内数值标准化/PCA、BatchNorm eval、FM、DNN、Prior shift、Sigmoid | 仅支持第 5.5 节算子子集；不支持控制流/训练态/自定义算子；Platt 校准需外部后处理 |
| LightGBM | 根包 `LGEnsembleFromFile` / `FromReader` | text、JSON；版本 `v2`、`v3`、`v4` | gbdt、rf、dart、linear tree；多分类、类别分裂、完整 objective 输出转换 | 不解析 LightGBM 旧版二进制之外的私有扩展；`custom` objective 输出 raw |
| scikit-learn | 根包 `SKEnsembleFromFile` / `SKEnsembleFromReader` | pickle protocol `0`、`4`、`5`；NumPy 1.x / 2.x dtype | GBDT、DecisionTree、ExtraTree、RandomForest、ExtraTrees、HistGradientBoosting | 字符串/对象类别、自定义 `init_`、自定义 loss、Pipeline、任意 Python 预处理器不支持 |
| 旧版 XGBoost 二进制 | 根包 `XGEnsembleFromFile` / `XGEnsembleFromReader` | legacy binary | gbtree、gblinear、dart；多分类、缺失值 | 保持旧实现语义与线程限制；新模型建议使用原生 JSON/UBJSON 或 ONNX |

## 2. XGBoost 原生支持

### 2.1 模型与目标函数

- booster：`gbtree`、`dart`、`gblinear`
- 目标函数：
  - `binary:logistic`、`reg:logistic`、`binary:logitraw`
  - `multi:softprob`、`multi:softmax`
  - `count:poisson`、`reg:gamma`、`reg:tweedie`
  - `reg:squaredlog1perror`、`binary:hinge`
  - `survival:aft`、`survival:cox`
  - `reg:normal`、`reg:quantileerror`、`reg:expectileerror`
  - 恒等映射的回归 / 排序目标（如 `reg:squarederror`、`reg:linear`、`reg:absoluteerror`、`reg:pseudohubererror`、`rank:*`）
- 支持数值分裂（严格 `<`）、缺失值 NaN/default child、类别分裂、vector-leaf（`multi_output_tree` / `size_leaf_vector > 1`）、DART `weight_drop`、`iteration_indptr`、`tree_info`、`num_parallel_tree`。

### 2.2 输出形状

| objective / 模型 | `Predict`（transformed） | `PredictRaw`（raw） |
|---|---:|---:|
| `binary:logistic` / `reg:logistic` | 1 个正类概率 | 1 个 margin |
| `multi:softprob` | `num_class` 个概率 | `num_class` 个 margin |
| `multi:softmax` | 1 个类别 id | `num_class` 个 margin |
| vector-leaf 多目标 / `reg:normal` | `num_targets` 个值 | `num_targets` 个值 |
| 恒等回归 / 排序 | 1 个值 | 同左 |

可用 `OutputGroups()` 获取 raw 宽度，`TransformedOutputGroups()` 获取 `Predict` 宽度。

### 2.3 限制

- `xgb.Load` / `xgb.LoadReader` 当前先读取完整模型字节再解析；大模型频繁热更新时注意瞬时内存峰值，建议复用 `LoadBytesWithOptions` 或避免并发重复读取。
- 非 `NaN` 的缺失值哨兵必须由调用方在预测前转换为 `NaN`；`NaN` 是唯一缺失值标记。
- 自定义 objective / 自定义 metric 训练逻辑不在推理范围内。
- 旧版 XGBoost 二进制模型请使用根包 `XGEnsembleFromFile` 或 `XGEnsembleFromReader`。

## 3. LightGBM 支持

- 格式：text 与 JSON；版本 `v2`、`v3`、`v4`
- 模型类型：`gbdt`、`rf`、`dart`；支持 linear tree（`is_linear=1`，含单叶子线性树）
- objective / 输出转换：覆盖 LightGBM 4.7.0 全部 objective：
  - 回归：`regression`（含 `sqrt`）、`regression_l1`、`huber`、`fair`、`poisson`、`quantile`、`mape`、`gamma`、`tweedie`
  - 分类：`binary`（`sigmoid`）、`multiclass`/`softmax`、`multiclassova`/`ova`（`num_class`、`sigmoid`）
  - 交叉熵：`cross_entropy`/`xentropy`、`cross_entropy_lambda`/`xentlambda`
  - 排序 / 自定义：`lambdarank`、`rank_xendcg`、`custom` 输出 raw
  - 大小写与别名归一；非法 `sigmoid` / `num_class` / 未知参数会返回错误
- `average_output`（随机森林）与 `loadTransformation=false` 时输出 raw score。
- 支持类别特征（one-hot / bitset）及缺失值路由。
- 限制：自定义 objective 无法在预测侧执行；不支持额外私有模型扩展。

## 4. scikit-learn 支持

- pickle 协议：`0`、`4`、`5`；NumPy 1.x/2.x 结构化 dtype；旧 56 字节与新 96 字节树节点布局
- 模型：
  - `GradientBoostingClassifier` / `GradientBoostingRegressor`
  - `DecisionTree*` / `ExtraTree*`
  - `RandomForest*` / `ExtraTrees*`（分类/回归）
  - `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`
- 支持：现代 `DummyClassifier` / `DummyRegressor` / `"zero"` 初始化、log-loss / exponential / identity link、多分类 softmax、early stopping 实际树数量、缺失值、类别特征 bitset/hash、`float32` 输入语义、OrdinalEncoder 类别表。
- 限制：字符串/对象类别会被拒绝；自定义 `init_` 预测器、自定义 loss、Pipeline、任意 Python 预处理器不支持。

## 5. ONNX 支持

### 5.1 支持的节点与图结构

- `TreeEnsemble`（`ai.onnx.ml` opset 5）
  - 节点模式：`BRANCH_LEQ`、`BRANCH_LT`、`BRANCH_GTE`、`BRANCH_GT`、`BRANCH_EQ`、`BRANCH_NEQ`、`BRANCH_MEMBER`
  - `BRANCH_MEMBER` 使用 `membership_values`（`NaN` 分隔多个集合），按精确浮点集合成员判断（支持负数、小数；`NaN` 输入走缺失值路由）
  - `n_targets`（单/多输出）、`leaf_targetids` / `leaf_weights`
  - `aggregate_function`：`SUM`、`AVERAGE`（`MIN`、`MAX` 明确拒绝）
  - `nodes_missing_value_tracks_true`
- `TreeEnsembleClassifier`
- `TreeEnsembleRegressor`
  - `n_targets`（单/多输出）
  - `aggregate_function`：`SUM`、`AVERAGE`（`MIN`、`MAX` 明确拒绝）
  - `base_values`（单值广播或逐 target）
  - 多 target 叶子：自动生成 vector-leaf 树或标量 target 树
- 节点模式：`LEAF`、`BRANCH_LT`、`BRANCH_LEQ`、`BRANCH_GT`、`BRANCH_GTE`、`BRANCH_EQ`、`BRANCH_NEQ`
- 缺失值：`nodes_missing_value_tracks_true`（`BRANCH_NEQ` 对 `NaN` 视为 true，与 ONNX Runtime 一致）
- 基于 tensor 的属性变体：`nodes_values_as_tensor`、`target_weights_as_tensor`、`class_weights_as_tensor`、`base_values_as_tensor`
- `post_transform`：`NONE`、`LOGISTIC`、`SOFTMAX`（`PROBIT`、`SOFTMAX_ZERO` 拒绝）；`TreeEnsemble` 的整数编码与 ONNX Runtime 一致：`0=NONE`、`1=LOGISTIC`、`2=SOFTMAX`、`3=SOFTMAX_ZERO`、`4=PROBIT`（ONNX schema 文档中 `1/2` 的文字顺序与 ONNX Runtime 实际枚举相反，Boostree 选择与 ONNX Runtime 对齐以便影子对比）
- 图包装节点：
  - 支持无状态透传：`Identity`、`Cast`、`ZipMap`、`Reshape`、`Flatten`、单输入 `Concat`
  - `ZipMap` 仅作为输出格式包装；Boostree 仍返回概率张量视图，不返回 ONNX map 对象
  - `Reshape` / `Flatten` 仅作为保持行主序特征顺序的透传包装
  - 多输入 `Concat` 拒绝
  - 未知图节点拒绝，并报出 `op_type` 与节点名
- 输入/输出：纯 Go protobuf 解析，不依赖 ONNX Runtime

### 5.2 不支持的 ONNX 项

- `aggregate_function`：`MIN`、`MAX`
- `post_transform`：`PROBIT`、`SOFTMAX_ZERO`
- 图中有多个 tree ensemble 节点
- 除上述外的任意包装/计算节点（如 `Add`、多输入 `Concat`）
- ONNX 模型不包含训练统计：`TreeSHAP` / `PredictInteractions` / gain/cover `FeatureImportance` 返回错误；`Weight` 重要性仍可用

### 5.3 ONNX 输出语义

| 模型 | `Predict` 输出 |
|---|---|
| `TreeEnsemble` | 每行 `n_targets` 个值；`SUM` 为各树贡献之和，`AVERAGE` 按树数平均，`post_transform` 在聚合后应用 |
| `TreeEnsembleClassifier` 二分类 logistic | 每行 1 个正类概率 `p1`（对应 ONNX `[batch, 2]` 第二列） |
| `TreeEnsembleClassifier` 多分类 softmax | 每行 `num_class` 个概率 |
| `TreeEnsembleRegressor` | 每行 `n_targets` 个值，按 `post_transform` 转换 |
| 含 `ZipMap` 包装 | 仍返回概率张量，不返回 map |

`Model.OutputSpec()` 会把上述语义显式化：`TreeEnsembleClassifier`（`LOGISTIC`）与 `binary:logistic`/`reg:logistic` 为 `positive_probability`；`SOFTMAX` / `multi:softprob` 为 `class_probabilities`；`multi:softmax` 与 `binary:hinge` 为 `class_id`；回归为 `regression`；多目标/vector-leaf 为 `multi_target`；`binary:logitraw` 与无后处理的 ONNX 分类器为 `raw_margin`。ONNX 分类器的 `classlabels_int64s` 暴露在 `OutputSpec.ClassLabels`。

### 5.4 建议的导出方式

1. 优先使用与模型训练版本匹配的 `onnxmltools` / `xgboost` 导出。
2. 分类器若导出 `ZipMap`，加载时仍可得到概率张量；如只需要张量可直接在导出时关闭 `ZipMap` 以减少包装。
3. 回归 / 多输出模型请检查 `n_targets`、`base_values` 与 `post_transform`，并使用 `cmd/verify` 与 ONNX Runtime 结果做回归。

### 5.5 DeepFM / 神经 ONNX 子集

`deepfm` 包提供纯 Go 的 DeepFM ONNX 推理入口，完整设计见 `docs/deepfm-support-design.md`。

- **输入布局**：
  - 两输入：`x_cat`（int64 `[N,F]`）+ `x_num`（float32 `[N,D]`）；
  - 单输入：`input_features`（float32 `[N,F+D]`），图内通过 `Slice` + `Cast` 得到类别索引；
  - 支持动态 batch（`batch` 符号维），batch=0 返回 0 行结果。
- **算子子集**：`Gather`、`GatherElements`、`Concat`、`Reshape`、`Shape`、`Slice`、`Squeeze`、`Unsqueeze`、`Flatten`、`Transpose`、`Expand`、`Tile`、`Split`、`Add`、`Sub`、`Mul`、`Div`、`Pow`、`Min`、`Max`、`Clip`、`ReduceSum`、`ReduceMean`、`Softmax`、`LogSoftmax`、`MatMul`、`Gemm`、`BatchNormalization`（eval）、`Relu`、`Sigmoid`、`Tanh`、`LeakyRelu`、`Gelu`、`Erf`、`HardSwish`、`Swish`、`Mish`、`Softplus`、`Dropout`（eval）、`LayerNormalization`、`Identity`、`Cast`、`Constant`。
- **执行与内存**：`internal/onnxrt` 使用 workspace arena 与张量/临时缓冲池化（`sync.Pool`），形状/步长/坐标等元数据均从 arena 分配，张量头内联复用形状并可缓存元素数；加载期执行编译期简化：消除 `Identity` 别名、在参数全为常量初始化器时折叠 `BatchNormalization` 的 `scale/sqrt(var+eps)` 与偏移、融合 `Gemm → BatchNormalization → 激活` 链（单消费者且非图输出）、预编译热路径属性、为 `transB=1` 常量权重预转置 B（上限 1M 元素，保持逐输出 k 顺序）；逐元素算子具备标量/同形/行向量快路径，2D `MatMul` 走 k-major 连续累加，末轴 `Slice` 为连续行拷贝，连续轴 `ReduceSum`/`ReduceMean` 走块归约；`Split`/`LayerNormalization` 等多输出算子支持任意输出数（`stepOuts` 复用）；可完全覆写的算子使用未清零张量分配。DeepFM fixture 上 `PredictOne`/`Predict` 预热后为 `0 B/op, 0 allocs/op`（单行约 6–8 µs/op，基线 ~32 µs/op）。
- **批量并行**：批量 `Predict` 支持 `PredictOptions.Workers` 按行分块并行（`0` 自动，仅当模型通过静态并行安全分析且所有带形状的输入均声明动态 batch、batch ≥ 32 时启用）。分析器对 `Shape` 传播、batch 轴归约（`ReduceSum`/`ReduceMean` 等）、`Concat`/`Split`/`Softmax`/`LogSoftmax`/`GatherElements`/`LayerNormalization` 跨 batch 轴使用、`Transpose` 轴交换等情形保守拒绝，回退串行；`PredictOne` 与固定 batch 模型始终串行。分块任务/结果/workspace 均复用池化对象，64 行 `Workers=4` 稳态为 64 B/op、4 allocs/op（结果 shape 克隆与池开销）；并行结果与逐块串行一致（测试覆盖 Workers 2/3/4/8）。
- **语义约定**：
  - `BatchNormalization` 仅支持推理态（`training_mode=0` 或省略），使用 `input_mean`/`input_var`；
  - `Dropout` 仅支持推理态（`training_mode` 为 false/省略），否则拒绝；
  - `Cast` 支持 `FLOAT -> INT64/INT32`（向零截断）、`INT32/INT64 -> FLOAT` 等常见组合；
  - `Clip` 支持 float32 与 int64（embedding `clamp`）；
  - `Slice` 支持正 step、负轴/负索引与 `INT64_MAX` 结束值截断。
- **不支持**：
  - 控制流（`If`/`Loop`/`Scan`）、训练/反向算子、自定义 domain/Function、external data、SparseTensor、字符串/序列/Map、FP16/BF16/量化类型；
  - `Where`、`ConstantOfShape`、`ReduceProd`、`ReduceMax`、`ReduceMin` 与布尔张量算子（当前 Tensor 仅支持 float32/int32/int64）；
  - `Split` 的负 `step`/非标准导出形态、`Expand` 的负维度等非常规语义。
- **DeepFM 契约**：
  - `Model.InputSpec()` 返回 `two_input` 或 `single_input`、输入名及静态宽度（`Fields` / `Numerics`）；
  - `Model.ValidateFeatureLayout(fields, numerics)` 在加载后尽早校验线上类别字段数与数值维（单输入模型校验 `fields+numerics` 等于展平宽度）；
  - `Model.OutputSpec()` 通过追踪图输出生产者（穿透 `Identity`/`Cast`/`Reshape`/`Squeeze`/`Unsqueeze`/`Flatten`/`Dropout`）识别 `probability`（输出为 `Sigmoid`）或 `logit`；
  - `OutputSpec.CalibrateInPlace(scores, platt)` 保证“logit → sigmoid（如需）→ Platt”各只执行一次；`ValidatePlatt` 校验参数有限性。
- **后处理**：
  - 模型输出已包含图内 `Sigmoid` 与 `prior_logit_shift`；
  - Platt 校准参数（`meta.json` 的 `platt`）不包含在 ONNX 图内，Go 侧可用 `deepfm.PlattParams` / `OutputSpec.CalibrateInPlace`（或 `ApplyPlatt` / `ApplyPlattInPlace`）按训练脚本公式后处理。
- **测试**：独立测试脚本 `testscripts/deepfm_train_export.py` 提供 DeepFM 训练/导出/ORT 校验（`python testscripts/deepfm_train_export.py`），`testscripts/deepfm_smoke_test.py` 端到端比对 Go `deepfm` 推理；`deepfm/testdata/gen_fixtures.py` 复用该脚本导出 two/single ONNX 与 ORT 黄金输出，`go test ./deepfm` 对齐容差 `1e-4`。扩展算子由 `deepfm/testdata/gen_extra_ops.py` 生成 `extra_*.onnx` 与 `extra_ops.json`（ORT 黄金输出，opset 20/24），由 `TestDeepFMExtraOpsMatchORT` 校验。

## 6. 跨格式语义差异

同一训练模型分别加载原生格式与 ONNX 时，以下差异可能导致“静默不一致”：

| 项目 | 原生 XGBoost JSON/UBJSON | ONNX | Boostree 处理 / 建议 |
|---|---|---|---|
| 默认迭代范围 | 若存在 `best_iteration`，默认使用 `best_iteration+1` | 通常无 `best_iteration`，默认使用全部迭代 | 影子对比时显式传 `PredictOptions{AllIterations: true}` 或 `IterationEnd`；或加载原生模型时设置 `LoadOptions.IgnoreBestIteration: true` |
| `base_score` 口径 | XGBoost 1.x 与 2.x/3.x 存储口径不同，按模型版本/objective 做 margin 转换 | ONNX `base_values` 按 ONNX 语义直接参与输出 | 用同一输入比较 raw margin；`cmd/verify -raw` 可定位差异 |
| DART | 使用 `weight_drop` 逐树加权 | ONNX 导出不保证保留 DART 权重，可能退化为普通树求和 | 做 DART 模型迁移时单独验证，必要时使用原生 JSON/UBJSON |
| `num_parallel_tree` / RF | 原生保留迭代与并行树信息 | ONNX 通常展平为树集合，`AVERAGE` / `SUM` 由 `aggregate_function` 表达 | 核对 `aggregate_function` 与预测结果 |
| 缺失值 / 类别编码 | 原生语义（`<`、缺失路由、类别集合/bitset 等） | 取决于导出器生成的 ONNX 节点模式与属性 | 使用 `cmd/xgb-inspect` 与 `cmd/verify` 检查元数据与预测 |
| 精度 | XGBoost 原生运行时为 float32 | ONNX 属性 float32；部分导出中间节点可能是 double | Boostree 统一 `xgb` 公共 API 为 float32，根包为 float64 兼容层；比较时使用对应容差 |

## 7. 接入工具

- `go run ./cmd/xgb-inspect [-json] [-per-tree] [-importance weight|total_gain|gain|total_cover|cover] [-keep-stats] model.{json,ubj,onnx}`
  - 支持判定与契约字段来自 `xgb.ProbeBytesWithOptions`（`ProbeReport`），与库 API 一致；
  - 输出支持的格式、支持等级、booster、objective、特征数、类别数、目标数、树数、迭代数、`best_iteration`、输出组数、`output`（`kind`/`groups`/`raw_groups`/`raw_transformer`/`class_labels`）、`features`（`num_features`/`names`/`types`/`missing_policy`）、`warnings`、attributes、feature names/types、base score、树深度/节点/叶子统计，并判断当前版本是否支持该模型。
- `go run ./cmd/compare -models M1,M2[,...] -data eval.csv [-metric auc|logloss|rmse|mae|accuracy|mlogloss|brier] [-bootstrap 200] [-json]`
  - 带标签稠密 CSV/TSV（默认最后一列为标签，可用 `-label-col` 指定列名/序号），输出各模型指标与相对 baseline 的配对 Bootstrap 均值差、95% CI、胜率与 p 值。
- `go run ./cmd/verify -model model.onnx -data features.tsv -ref reference.txt [-raw] [-tol 1e-5]`
  - 读取 dense TSV/CSV 或 libsvm 输入，与 onnxruntime/Python 导出的参考输出比较，输出 `max_abs_diff`、mismatch 数量，并在超差时返回非零退出码。
  - `-raw` 比较 raw margin；默认比较 transformed 输出。
  - libsvm 默认 1-based 列号，0-based 文件传 `-libsvm-zero-based`。
- `go run ./cmd/xgb-convert -in MODEL -out PATH [-to xgbjson|onnx] [-verify -data golden.tsv] [-tol 1e-5] [-raw]`
  - 在 ONNX 树集成与 XGBoost JSON 之间互转（`-to` 省略时按 `-out` 后缀推断，否则 `xgbjson`）；
  - `-verify` 加载转换后的模型，在给定数据（dense TSV/CSV 或 libsvm）上与输入模型的预测对比，输出 `max_abs_diff` 与 mismatch 数量；验证时固定使用全部迭代（`AllIterations`）以消除 `best_iteration` 默认范围差异。

## 7.1 导出、量化与错误契约

- `xgb.Load*` 失败返回 `*xgb.LoadError`：包含 `Path`、`Format`、`Level`（`stable`/`experimental`/`placeholder`/`unsupported`）、`Op`、`Msg` 与 `Hint`；`xgb.SupportTable()` 列出格式支持等级。
- `Model.ExportXGBoostJSON[File]` 输出 XGBoost 3.x JSON（BFS 节点布局、浮点数组保留小数形式、DART `weight_drop`、类别分裂与 `base_score` 逆变换）；拒绝 vector-leaf、`split_type=2` 成员集合与 `<`/`<=` 之外的比较算子。
- `Model.ExportONNX[File]` 输出 `TreeEnsembleRegressor` / `TreeEnsembleClassifier`；支持恒等、`binary:logitraw`、`binary:logistic`/`reg:logistic`、`multi:softprob`/`multi:softmax`（softmax 导出为概率分类器）；拒绝 gblinear、vector-leaf、类别/成员分裂与 nonlinear 目标。
- `Model.QuantizeThresholds` 按特征对数值阈值做 int8 仿射量化（叶子不变，类别/EQ/NE 跳过）；用 `CheckQuantizedParity[WithGate]` 与 `StrictQuantizeGate()`/`DefaultQuantizeGate()` 验证精度影响。当前紧凑 arena 不会因该 API 降低内存占用。
- `xgb.Reloadable` 提供原子热更新：`Reload`/`ReloadBytes` 失败时保留旧模型；预测方法均基于单次快照。
- `xgb.ProbeFile` / `ProbeBytes` / `ProbeBytesWithOptions` 返回 `ProbeReport`：无法解析或不支持时 `Supported=false`，仍尽量给出 `Format`/`SupportLevel`、`Reason`（含不支持节点的 `op_type`/节点名）与 `Hint`；`Warnings` 列出 `best_iteration`、DART、`num_parallel_tree` 等跨格式注意项。
- `Model.FeatureSpec()` + `FeatureSchema` / `Model.ValidateFeatureSchema` 校验特征数量、名称与类型顺序；`MissingPolicy=nan_only` 明确只有 `NaN` 是 missing，数值 `0` 不会被改写为 `NaN`。
- `Reloadable.Snapshot()` / `LastError()` / `ReloadWithVersion` / `ReloadBytesWithVersion` 记录 `Model`、`Info`、`Source`、`Version`、`LoadedAt` 与最近一次失败原因；失败 reload 不覆盖当前快照。

## 8. 迁移与发布说明

Boostree 由 `go-xgboost` 更名并重写而来：

- Go module：`github.com/llgoer/boostree`
- 根包：`boostree`，保留历史 `Ensemble` API
- 现代 XGBoost：`github.com/llgoer/boostree/xgb`
- 旧包 `github.com/llgoer/go-xgboost` 到 Boostree 的迁移请以当前 `README.md` / `README_CN.md` 的导入路径与示例为准。

发布节奏与变更记录见 `CHANGELOG.md` / `CHANGELOG_CN.md`；推荐生产项目 pin 具体 commit 或 tag。
