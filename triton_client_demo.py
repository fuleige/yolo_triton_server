
import numpy as np
import tritonclient.grpc as grpcclient
import tritonclient.http as httpclient


def main():

    # 创建 gRPC 客户端
    client = httpclient.InferenceServerClient(url="172.17.0.4:8000")

    # 1. 列出所有支持的模型
    print("=== 列出所有支持的模型 ===")
    repository_index = client.get_model_repository_index()
    for model in repository_index:
        print(model)

    print("=== 列出所有支持的模型 end ===\n")
    print("=== 测试 下载 ===")

    # 2. 测试 下载
    image_url = "http://127.0.0.1:9090/bus.jpg"
    image_url_numpy = np.frombuffer(image_url.encode("utf-8"), dtype=np.uint8)[None, :]

    image_url_tensor = httpclient.InferInput("file_url", image_url_numpy.shape, "UINT8")
    image_url_tensor.set_data_from_numpy(image_url_numpy, binary_data=True)

    image_data_tensor = httpclient.InferRequestedOutput("file_data")
    
    infer_response = client.infer(model_name="Downloader", inputs=[image_url_tensor], outputs=[image_data_tensor])
    
    image_buffer = infer_response.as_numpy("file_data")

    # 3. 测试模型推理
    print("=== 测试模型推理 ===")
    image_url_tensor = httpclient.InferInput("image_url", image_url_numpy.shape, "UINT8")
    image_url_tensor.set_data_from_numpy(image_url_numpy, binary_data=True)

    bbox_tensor = httpclient.InferRequestedOutput("detect_result")

    infer_response = client.infer(model_name="YoloPipeLine", inputs=[image_url_tensor], outputs=[bbox_tensor])

    detect_result = infer_response.as_numpy("detect_result")
    print(detect_result)

    

if __name__ == "__main__":
    main()