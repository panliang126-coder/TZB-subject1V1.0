下面是对 PDF《**“天智杯”人工智能挑战赛在线平台——镜像上传说明**》的完整信息提取与整理。

---

# 天智杯人工智能挑战赛——镜像上传说明

## 文档目的

各参赛团队需要将算法封装为 **Docker 镜像**，上传至 **阿里云容器镜像服务（ACR）**，然后在**天智杯在线平台**提交镜像信息进行自动测评。

---

# 整体流程

```text
注册阿里云账号
        │
        ▼
创建私有镜像仓库
        │
        ▼
本地编写 Dockerfile
        │
        ▼
Docker Build 构建镜像
        │
        ▼
Docker Push 上传到阿里云
        │
        ▼
登录天智杯官网
        │
        ▼
填写镜像地址
        │
        ▼
等待自动测评
```

---

# 第一步：注册阿里云容器镜像服务

登录阿里云容器镜像服务（ACR）：

> [https://cr.console.aliyun.com/cn-beijing/instances/repositories](https://cr.console.aliyun.com/cn-beijing/instances/repositories)

完成：

* 注册阿里云账号
* 登录阿里云
* 进入镜像仓库页面

---

# 第二步：创建个人实例

需要：

* 设置 Registry 登录密码
* 创建 **私有本地镜像仓库（Private Repository）**

这是后续 push 镜像的位置。

---

# 第三步：本地制作 Docker 镜像

## 官方要求

镜像中必须包含：

* 算法程序
* 所有运行环境
* 所有依赖库
* 启动脚本

程序放置位置要求：

```
/workspace
```

CUDA 版本要求：

```
CUDA 12.0
```

推荐基础镜像：

```dockerfile
FROM nvidia/cuda:12.0.0-cudnn8-runtime-ubuntu18.04
```



---

## Dockerfile 示例

安装依赖：

```dockerfile
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    libjpeg-dev \
    libpng-dev
```

复制程序：

```dockerfile
COPY . /workspace
```

设置工作目录：

```dockerfile
WORKDIR /workspace
```

启动命令：

```dockerfile
CMD ["python", "run.py", "/input_path", "/output_path"]
```

说明：

* `python`：解释器
* `run.py`：程序入口
* `/input_path`：评测数据目录（平台自动挂载）
* `/output_path`：输出结果目录（程序需写入结果）

**评测时无需修改输入输出路径。**

---

# 第四步：构建 Docker 镜像

Dockerfile 与程序放在同一目录。

执行：

```bash
docker build -t tianzhibei/detections:v0.1 .
```

其中：

```
tianzhibei/detections:v0.1
```

就是本地镜像名称。

---

# 第五步：上传镜像到阿里云

## 登录仓库

```bash
docker login \
--username=tianzhibei \
registry.cn-beijing.aliyuncs.com
```

---

## 打 Tag

```bash
docker tag [ImageId] \
registry.cn-beijing.aliyuncs.com/tianzhibei/compete:[镜像版本号]
```

例如：

```bash
docker tag abcd1234 \
registry.cn-beijing.aliyuncs.com/tianzhibei/compete:v1
```

---

## Push

```bash
docker push \
registry.cn-beijing.aliyuncs.com/tianzhibei/compete:[镜像版本号]
```

例如：

```bash
docker push \
registry.cn-beijing.aliyuncs.com/tianzhibei/compete:v1
```



---

# 第六步：提交到天智杯官网

进入：

**赛题详情页面**

点击：

```
上传镜像
```

填写：

* 阿里云镜像地址
* 镜像版本

提交后：

平台自动拉取镜像并进行测评，完成后可查看测评结果。

---

# 平台运行方式（非常重要）

程序启动方式固定：

```bash
python run.py /input_path /output_path
```

因此：

程序必须提供：

```text
run.py
```

运行时目录：

```
/workspace
```

输入数据：

```
/input_path
```

输出目录：

```
/output_path
```

其中：

* `/input_path`：平台自动挂载测试数据
* `/output_path`：程序必须将预测结果写入该目录

---

# Docker 镜像要求总结

| 项目   | 要求                                              |
| ---- | ----------------------------------------------- |
| CUDA | 12.0                                            |
| 工作目录 | `/workspace`                                    |
| 程序入口 | `run.py`                                        |
| 输入目录 | `/input_path`                                   |
| 输出目录 | `/output_path`                                  |
| 基础镜像 | `nvidia/cuda:12.0.0-cudnn8-runtime-ubuntu18.04` |
| 镜像仓库 | 阿里云 ACR 私有仓库                                    |
| 提交方式 | 天智杯官网填写镜像信息                                     |

---

# 关键注意事项

1. **CUDA 版本必须为 12.0**，否则可能无法在评测平台运行。
2. **程序入口固定为 `run.py`**，需支持命令行参数：`/input_path` 和 `/output_path`。
3. **所有依赖必须打包进 Docker 镜像**，评测环境不会额外安装依赖。
4. **测试数据由平台自动挂载到 `/input_path`**，程序无需自行下载或指定路径。
5. **预测结果必须输出到 `/output_path`**，否则平台无法获取评测结果。
6. **镜像需先上传至阿里云 ACR，再将镜像信息提交至天智杯平台进行评测**。 


我把你上传的 《提交规范》 提炼成了一个 比赛交付 Checklist + 技术约束图，重点是和你现在的 YOLO11-OBB（Ultralytics） 方案相关的地方。

这个文档里最关键的一点：评测环境不是 NVIDIA CUDA，而是华为昇腾 910B3（Ascend NPU）。这会直接影响你最终的部署方案。

### 一、提交物清单

技术报告

必须

按官方模板上传，用于说明算法原理、模型结构、训练策略等。

Docker 镜像

必须

包含算法程序 + 全部依赖环境。

镜像 Tag

必须

导出前必须保留有效 tag。

镜像大小

≤ 30 GB

超过 30GB 无法提交。

### 二、评测环境（最重要）

### 官方评测硬件

| 项目           | 要求                              |
| ------------ | ------------------------------- |
| CPU 架构       | aarch64 / ARM64                 |
| 操作系统         | Kylin Linux Advanced Server V10 |
| 加速卡          | Ascend 910B3                    |
| 驱动版本         | 25.0.rc1.1                      |
| CANN Toolkit | ≤ 8.1.RC1                       |

意味着什么？

* 你现在训练用的 YOLO11 + CUDA + A100 没问题。

* 但 最终提交镜像不能依赖 NVIDIA CUDA。

* 需要转换到 昇腾推理（ONNX → OM）。

* 镜像必须是 ARM64 架构。

### 三、资源限制

### 单镜像限制

NPU：1 张 Ascend 910B3

CPU：8 逻辑核

内存：16 GB

SHM：4 GB

对你比赛的影响

* 不要使用超大 batch。

* 推理时建议 batch=1~4。

* 模型大小尽量控制在 YOLO11n/s/m。

* YOLO11x 可能吃紧。

### 四、输入输出规范

### 输入

容器内路径

/input_path

### 输出

容器内路径

/output_path

### 输出格式

* 每张图片输出 1 个 XML

* XML 格式与训练集一致

* 文件名与图像同名

示例

| 输入      | 输出      |
| ------- | ------- |
| 1.tif   | 1.xml   |
| abc.tif | abc.xml |

要求：

必须遍历 /input_path 中的所有图像并生成对应 XML。

### 五、程序启动方式

### 官方调用命令

python run.py /input_path /output_path

因此你的镜像里必须有：

* /workspace/run.py

* 支持两个命令行参数

* 自动读取输入目录

* 自动写出 XML 结果

### 六、与你当前 YOLO11-OBB 的关系

### 最关键的技术路线图

训练阶段（你现在）

保持不变

导出

ONNX 导出

推荐

昇腾转换

ATC 转 OM

必须

部署

ARM64 Docker

最终提交

### 七、我最建议你的比赛方案

### 推荐配置

| 阶段       | 建议          |
| -------- | ----------- |
| 训练       | YOLO11m-obb |
| 输入尺寸     | 1024        |
| 训练设备     | 8×A100      |
| 导出       | ONNX        |
| 部署       | Ascend OM   |
| 推理 batch | 1           |
| 输出       | XML         |

### 最后给你一句关键结论

你现在的 CUDA 训练方案没问题，但 最终提交一定要做“YOLO11 → ONNX → Ascend OM → ARM64 Docker” 这一步，否则镜像在官方评测环境（910B3）上无法运行。

YOLO11-OBBONNXAscend OMARM64 Docker910B3

### 你接下来最应该做的

* 先把 YOLO11m-obb 训练到最好成绩。

* 确认 ONNX 导出正常。

* 提前在 昇腾环境 做一次推理验证（不要等最后一周）。

* 实现 XML 输出脚本。

* 制作 ARM64 Docker。    

