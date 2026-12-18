# 十条本地图文演示数据

五个文搜图和五个图搜文案例共享十张图片。案例是已有模型的精选成功例，不能当作完整数据集准确率。`test.py --check` 会重新计算本包图像与文本特征，并与独立教师 FP32 参考比较。

- `data.csv`：从根目录原始 `data.csv` 精确抽取的十条完整源记录，按 `cases.json` 的 gallery 顺序排列；保留所有原字段及原始文本、网址和哈希。
- `images/`、`cases.json`、`reference.npz`：现成的本地演示图片、原始案例和独立参考。
- `restore_sources/`：原始案例及独立教师参考的恢复副本，不含学生代码生成的答案。

在上一层项目目录执行以下命令，可离线核对图片并恢复案例、参考文件：

```bash
python -B demo_data/rebuild.py
```

如已删除图片，可从已有数据集目录按 CSV 中的 `raw/images/...` 路径恢复：

```bash
python -B demo_data/rebuild.py --source-root ./restored_datasets
```

只有显式加 `--download` 才会访问原图片网址；下载结果仍须通过原始 SHA-256 检查。普通运行和检查均使用包内文件，无需下载。请保留 `data.csv`、`rebuild.py`、`restore_sources/` 及十张演示图片。CSV 的 `raw/images/...` 是原数据集记录路径；本包运行时图片位于 `demo_data/images/`，不要修改这些源记录。
