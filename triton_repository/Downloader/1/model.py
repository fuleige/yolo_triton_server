
import triton_python_backend_utils as pb_utils
import numpy as np
import json
# import aiohttp
import urllib.request

class TritonPythonModel:

    def initialize(self, args):
        # model_config = json.loads(args["model_config"])
        # http_connect_pool_size = int(model_config["parameters"]["http_connect_pool_size"]["string_value"])
        # # 创建多个连接池
        # conn = aiohttp.TCPConnector(limit=http_connect_pool_size)
        # self.session = aiohttp.ClientSession(connector=conn)
        pass

    def execute(self, requests):
        responses = []
        for request in requests:
            file_url = pb_utils.get_input_tensor_by_name(request, "file_url").as_numpy()
            file_url = file_url[0].tobytes().decode("utf-8")

            with urllib.request.urlopen(file_url) as f:
                image_buffer = f.read()
            
            file_data_tensor = pb_utils.Tensor("file_data", np.frombuffer(image_buffer, dtype=np.uint8)[None, :])
            inference_response = pb_utils.InferenceResponse(output_tensors=[file_data_tensor])
            responses.append(inference_response)

        return responses

    # async def execute(self, requests):

    #     responses = []
        
    #     for request in requests:
    #         file_url = pb_utils.get_input_tensor_by_name(request, "file_url").as_numpy().decode("utf-8")
    #         async with self.session.get(file_url) as resp:
    #             file_data = await resp.read()
    #             file_data_tensor = pb_utils.Tensor("file_data", np.frombuffer(file_data, dtype=np.uint8))
    #             inference_response = pb_utils.InferenceResponse(output_tensors=file_data_tensor)
    #             responses.append(inference_response)
        
    #     return responses
            

    def finalize(self):
        # 关闭会话
        #self.session.close()
        pass
