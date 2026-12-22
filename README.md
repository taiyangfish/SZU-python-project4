# Project 4 — NumPy OpenCLIP 图文检索

用纯 NumPy + Pillow 从零复现 OpenCLIP（ViT-B/32）的推理过程，实现图像编码器、文本编码器、余弦相似度与对称 CLIP 对比损失，并支持「以文搜图」和「以图搜文」双向检索。不使用任何深度学习框架。

## 环境依赖

- Python 3.9+
- NumPy、Pillow

```bash
pip install -r requirements.txt
pip install flask
```

## 模型权重（重要）

`openclip.npz`（约 585 MB）**未随本仓库上传**，因为它超过了 GitHub 单文件 100 MB 的限制。

请先从网盘下载，并放到项目根目录：

> 下载链接：https://pan.baidu.com/s/1bkd18jKFQNPCAy1AdY0cbg （提取码：`nqf3`）

下载后目录结构应包含：

```
project4-multimodal-student/
├── openclip.npz          # 从这里放入
├── test.py
├── image_encoder.py
├── text_encoder.py
├── clip.py
└── demo_data/
```

## 文件结构

| 文件 | 说明 |
| --- | --- |
| `image_encoder.py` | 图像塔：TODO-01～06（切 patch、多头注意力、Transformer 块、CLS 池化、投影归一化） |
| `text_encoder.py` | 文本塔：TODO-07（因果注意力、EOT 池化） |
| `clip.py` | TODO-08～09：余弦相似度与对称对比损失 |
| `helpers.py`、`preprocess_image.py`、`preprocess_text.py` | 课程已提供，勿修改 |
| `openclip.npz` | 完整模型权重（需自行下载，见上） |
| `demo_data/` | 10 个演示案例的图片、文本与教师 FP32 参考 |
| `CHECKS.json`、`SOURCE-MANIFEST.json` | 课程检查规则与源文件清单 |
| `test.py` | 检查与检索入口 |

## 运行方式

在项目根目录执行（Windows PowerShell / macOS / Linux 均可）：

```bash
# 完整检查：与教师参考对比、计算 CLIP 损失、跑 10 个检索案例
python -B test.py --check
```

全部正确时输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS ... T2I-05 PASS
I2T-01 PASS ... I2T-05 PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

> 注：最后一行说明 10 个案例来自精选演示集，仅用于核对代码正确性，不代表在完整数据集上的检索准确率。

其他用法：

```bash
# 以文搜图
python -B test.py --text "a dog"

# 以图搜文（把 <图片> 换成实际路径）
python -B test.py --image ./demo_data/images/<某张图>.jpg

# 交互模式
python -B test.py --interactive
```

## 实现要点

- 纯 NumPy 手写：矩阵乘法、LayerNorm、GELU、多头注意力、softmax 均由 `reshape` / `transpose` / `@` 实现。
- 图像塔 12 层 / 宽 768 / 12 头，非因果注意力，取 CLS 池化；文本塔 12 层 / 宽 512 / 8 头，因果注意力，取首个 EOT（49407）位置池化。
- 权重方向：`patch_weight` / `qkv_weight` / `fc1` / `fc2` 为 `[out,in]` 需要转置；`visual.proj` 与 `text_projection` 为 `[in,out]`，不能转置。
- 相似度与损失：两塔输出先 L2 归一化，点积即余弦相似度；对比损失取两个检索方向的 log-sum-exp 交叉熵均值。

## 依赖与参考

- OpenCLIP ViT-B/32 预训练权重
- 深圳大学 Python 程序设计课程 Project 4
