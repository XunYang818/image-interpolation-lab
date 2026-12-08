# 实验二 · 图像插值

对随机划线和随机像素丢失分别使用最近邻、双线性和 RBF 插值恢复，并用 SSIM 和 L2 范数评价像素丢失实验。

## 目录

```text
image-interpolation-lab/
├── src/                      # 算法与运行入口
├── tests/                    # 单元测试
├── images/
│   ├── originals/             # 四张输入图像
│   └── results/
│       ├── task1_lines/       # 随机划线结果
│       └── task2_random_missing/  # 随机像素丢失结果
├── environment-lines.yml
└── environment-missing.yml
```

## 运行

将待处理图片放入 `images/originals/`。原图和生成结果均保存在本地的 `images/`，该目录由 Git 忽略。

在项目根目录打开 Miniforge Prompt。环境尚未创建时执行以下命令。

```powershell
conda env create -f environment-lines.yml
conda env create -f environment-missing.yml
```

运行两项任务及单元测试。

```powershell
conda run -n dip-lab2-lines python -B src/run.py lines
conda run -n dip-lab2-missing python -B src/run.py missing
conda run -n dip-lab2-lines python -B -m unittest discover -s tests -v
```

默认按原始分辨率处理，读取时按 EXIF 方向校正。同一张图的所有方法和比例共用该尺寸。试跑时可用 `--max-side 512` 将长边限制在 512 像素。`--seed` 可指定随机种子，默认值为 `20261203`。

全量重跑会更新 `images/results/` 内对应任务的图像和指标。用 `--image` 试跑时，结果写到 `images/results/single_image/`。用 `--output-dir` 可指定本次运行的输出目录。

```powershell
conda run -n dip-lab2-missing python -B src/run.py missing --image portrait.jpg --seed 42
conda run -n dip-lab2-missing python -B src/run.py missing --output-dir ../interpolation-results
```

## 结果与指标

- `task1_lines/` 每张图有处理用原图、划线图、掩膜、三种恢复图和 `comparison.png`。掩膜白色代表待恢复像素。
- `task2_random_missing/` 每张图有 10%～90% 的九组掩膜和恢复图，10%、50%、90% 有额外的对照图。每张图的指标见 `metrics.csv` 和 `metrics.png`。`all_metrics.csv` 保存完整明细，`mean_metrics.csv` 和 `mean_metrics.png` 给出四图等权平均结果。同一张图的各档掩膜来自同一随机排列，较低比例的缺失像素包含在较高比例中。

双线性在缺失像素上下各 8 行、左右各 31 列以内搜索包围该像素的四个已知角点，优先使用宽和高之和最小的矩形。若窗口内找不到矩形，就在上下行分别横向插值再纵向插值。缺少两侧支撑时用单轴线性或最近邻。RBF 默认使用至多 12 个已知近邻，采用局部线性径向基 `φ(r)=r`。三种方法均保留已知像素。

SSIM 按 RGB 通道计算后取均值。L2 是处理用原图与恢复图之间全部 RGB 分量差值的欧氏范数，使用 0～255 的像素值。L2 受图像尺寸影响，比较各算法时优先看同一张图的曲线。
