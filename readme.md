## 基本功能

- 基于Triton的Yolo模型推理服务, 实现对图片url的下载, 预处理, 模型推理, 后处理, 返回结果的整个流程
- 基于Triton的ensemble模型实现整个处理pipeline

## 系统环境

```bash
# 这个镜像支持cuda12.4
sudo docker pull nvcr.io/nvidia/tritonserver:24.05-py3
sudo docker run -itd --gpus all --shm-size 32g --privileged -p 18000:8000 -v $(pwd)/triton_repository:/models  nvcr.io/nvidia/tritonserver:24.05-py3
```

## 库安装

### 服务端
```bash
pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
# 图片解码库
pip install Pillow
```

### 客户端
```bash
pip install numpy tritonclient[all]
```

### 命令

```bash
# 容器内执行服务
tritonserver --exit-on-error=false --model-repository /models
```

- 任意可以连接到服务端的机器上执行

```bash
# 客户端执行测试
python triton_client_demo.py
```

## 实现功能模块

- triton_repository (包含所有模型)
    - Downloader 基于http协议(urllib库实现)实现文件下载
    - YoloPreProcess 对输入数据进行预处理
        - 包括对输入图片buffer数据进行解码(Pillow库实现)
        - 包括对输入图片数据进行resize(使用Pillow库实现)
        - 包括对输入图片数据进行归一化(将像素值从[0, 255]映射到[0, 1])
        - 包括对输入图片数据进行转置(从HWC转置为CHW)
    - YoloModel
        - 在文件下1下放置onnx模型
    - YoloPostProcess 对模型输出进行后处理
        - 从yolo模型的输出数据中解析出boxes, class_indexes, scores
    - YoloPipeLine
        - 基于Triton的ensemble进行整个流程处理
        - 完成基于图片url的下载, 预处理, 模型推理, 后处理, 返回结果

## Tips

- 在 config.pbtxt 中添加 max_batch_size 参数的值 > 0 时, 会在你指定的维度上添加一个 batch 维度, 值为 -1
    - 所以如果是模型, 如果指定了 max_batch_size, 那么配置文件中只需要指定之后的维度即可
    - 后端代码, 注意处理输入和输出的tensor细节, 避免取数据错误
