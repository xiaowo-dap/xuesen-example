# 基于卷积神经网络的血细胞图像分类与探索

## 1. 彩色图像分类

分类实验使用 MedMNIST 中的 BloodMNIST。数据集包含 17,092 张 64×64 彩色图像，实验沿用官方划分。八个类别包括嗜碱性粒细胞、嗜酸性粒细胞、幼红细胞、未成熟粒细胞、淋巴细胞、单核细胞、中性粒细胞和血小板。

图片在输入模型前像素值先除以 255。网络有两组卷积、ReLU 和最大池化，最后将特征展开，用一个线性层计算八个类别的得分。在 CPU 上训练 15 轮，第 14 轮的验证准确率最高，为 94.57%。使用这一轮的模型进行测试，3,421 张图像中正确分类了 3,201 张，准确率为 **93.57%**。

![彩色模型在测试集上的八类混淆矩阵](figures/rgb_confusion_matrix.png)
 
相关文件： [彩色分类 Notebook](rgb_baseline.ipynb) · [测试结果 CSV](rgb_results.csv) · [彩色模型权重](bloodmnist_rgb.pt)

## 2. 训练数据量的影响

从每类训练图像中按比例抽取样本，组成五组。分别训练 15 轮，验证集和测试集保持相同。在验证集上选择最优模型随后在测试集上测试。

| 训练集使用比例 | 实际训练图像数 | 最佳轮次 | 验证准确率 | 测试准确率 |
| ---: | ---: | ---: | ---: | ---: |
| 10% | 1,196 | 15 | 82.89% | 81.64% |
| 25% | 2,990 | 15 | 89.02% | 87.93% |
| 50% | 5,982 | 14 | 92.41% | 91.14% |
| 75% | 8,971 | 14 | 94.33% | 92.37% |
| 100% | 11,959 | 14 | 94.57% | 93.57% |

![五种训练数据比例对应的官方测试准确率](figures/data_size_test_accuracy.png)

在这组实验中，训练数据从 10% 增至 100% 时，测试准确率提高了 11.93 个百分点。
相关文件： [数据量 Notebook](data_size.ipynb) · [五组结果 CSV](data_size_outputs/results.csv) · [各组抽样索引](data_size_outputs/train_indices.npz)

## 3. 图像颜色的影响

先把同一批测试图像转为灰度，观察彩色模型的表现。随后将训练图和验证图也转为灰度，使用相同结构从头训练 15 轮，观察结果。

| 训练图像 | 测试图像 | 正确分类数 | 测试准确率 |
| --- | --- | ---: | ---: |
| 彩色 | 彩色 | 3,201 / 3,421 | 93.57% |
| 彩色 | 灰度 | 819 / 3,421 | 23.94% |
| 灰度 | 灰度 | 2,975 / 3,421 | 86.96% |

![彩色和灰度三种训练测试组合的准确率](figures/grayscale_comparison.png)

彩色模型直接测试灰度图时，准确率下降了 69.63 个百分点。使用灰度图重新训练后，模型能恢复大部分能力。这说明模型可能确实依靠颜色进行分类，但同时可以学习其他不同视觉信息。
相关文件： [灰度实验 Notebook](grayscale.ipynb) · [三组结果 CSV](gray_results.csv) · [灰度模型权重](bloodmnist_gray.pt)

## 4. 改变细胞在画面中的大小

这一部分使用之前训练完成的彩色模型。每次从原始图像的中心裁取一块正方形区域，再缩放至 64×64。1× 对应边长 200 像素，其他倍率的裁剪边长是 200 除以倍率后取整。

![血小板放大与单核细胞缩小的六张实际输入及预测](figures/zoom_inputs.png)

### 血小板放大

[PLATELET_19307 原图](data/PBC_dataset_normal_DIB/platelet/PLATELET_19307.jpg) 的 1× 输入与官方测试集中的一张图像逐像素一致。1× 时血小板得分接近 100%。放大到 2× 时，血小板仍是得分最高的类别。到 2.5× 时，单核细胞得分升至 88.32%，成为首选类别，3× 时达到 98.82%。

![血小板放大过程中八类预测概率的变化](figures/platelet_19307_zoom_scores.png)

### 单核细胞缩小

[MO_30511 原图](data/PBC_dataset_normal_DIB/monocyte/MO_30511.jpg) 的 1× 输入来自训练集，单核细胞得分为 99.15%。缩至 0.7× 后，模型给血小板最高分（79.68%），缩至 0.6× 时达到 99.51%。

![单核细胞缩小过程中八类预测概率的变化](figures/mo_30511_zoom_scores.png)

另一张单核细胞图像 [MO_28078](data/PBC_dataset_normal_DIB/monocyte/MO_28078.jpg) 缩至 0.6× 时，淋巴细胞得分最高（70.06%），血小板得分为 8.87%（但仍高于1× 时的得分）。  
相关文件 [所有倍率的预测记录](zoom_results.csv) · [血小板各倍率的前三名](figures/platelet_19307_zoom_top3.png)

## 5. 测试其他来源的图像

使用同一个彩色模型测试了 11 张数据集以外的图像。模型正确识别了 3 张显微照片中的 2 张、3 张俄语教材插图中的 1 张。5 张日常物品图像的最高 Softmax 得分都超过了 90%。下表展示了三张实际送入模型的图像。

| 实际输入 | 模型得分最高的类别 | Softmax 得分 |
| --- | --- | ---: |
| <img src="data/examples/real_eosinophil.png" width="96" alt="嗜酸性粒细胞显微照片"> 嗜酸性粒细胞照片 | 嗜酸性粒细胞 | 99.99% |
| <img src="data/examples/real_neutrophil.png" width="96" alt="中性粒细胞显微照片"> 中性粒细胞照片 | 嗜酸性粒细胞 | 约 100% |
| <img src="data/examples/everyday_blueberry.png" width="96" alt="白底蓝莓照片"> 蓝莓照片 | 幼红细胞 | 99.95% |

白底橙子也被预测为嗜酸性粒细胞，得分约为 100%。
相关文件： [单图推理 Notebook](predict.ipynb) · [全部 11 张图像的预测记录](external_results.csv)

## 数据集下载

将[BloodMNIST 64×64](https://zenodo.org/records/10519652)下载到本地

```bash
curl -fL 'https://zenodo.org/records/10519652/files/bloodmnist_64.npz?download=1' -o data/bloodmnist_64.npz
```

[PBC 官方数据](https://data.mendeley.com/datasets/snkd93bnjr/1)下载到本地

```bash
curl -fL 'https://data.mendeley.com/public-api/zip/snkd93bnjr/download/1' -o data/pbc_version_1.zip
unzip -j -n data/pbc_version_1.zip '*/PBC_dataset_normal_DIB.zip' -d data
unzip -n data/PBC_dataset_normal_DIB.zip -d data
```

## 数据与图像来源

- 分类实验使用 MedMNIST 团队整理的 BloodMNIST 64×64 版本。BloodMNIST 基于 Acevedo 等人发布的 PBC 外周血细胞图像，尺度实验直接使用 PBC 的原始 JPG。本目录收录尺度实验使用的四张 PBC 原图，尺度输入图由这些 JPG 中心裁剪并缩放得到。两个数据来源均标注 CC BY 4.0。[MedMNIST 数据说明](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py) · [PBC 原始数据](https://data.mendeley.com/datasets/snkd93bnjr/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 嗜酸性粒细胞照片由 Bobjgalindo 拍摄，中性粒细胞照片由 Ajay Kumar Chaurasiya 拍摄。两张照片均裁剪并缩放为 64×64，采用 CC BY-SA 4.0。[嗜酸性粒细胞原图](https://commons.wikimedia.org/wiki/File:Eosinophil_blood_smear.JPG) · [中性粒细胞原图](https://commons.wikimedia.org/wiki/File:WBC_%28neutrophil%29_at_centre%2C_numerous_erythrocytes_and_platelets_%28dot_like_bodies%29_in_Wright%27s_stained_peripheral_blood_smear_%28PBS%29_microscopy.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- 蓝莓照片由 Kevin Payravi 拍摄，整图缩放为 64×64，采用 CC BY-SA 4.0。[蓝莓原图](https://commons.wikimedia.org/wiki/File:Single_Blueberry.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
