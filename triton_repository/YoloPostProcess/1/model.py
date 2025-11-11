
import numpy as np
import triton_python_backend_utils as pb_utils
import json

class TritonPythonModel:

    def initialize(self, args):
        model_config = json.loads(args["model_config"])
        self.confidence_threshold = float(model_config["parameters"]["confidence_threshold"]["string_value"])

    def execute(self, requests):

        responses = []
        
        for request in requests:
            # 1. 从请求中获取模型输出
            yolo_output = pb_utils.get_input_tensor_by_name(request, "yolo_model_output")
            yolo_output = yolo_output.as_numpy()[0]

            image_scale = pb_utils.get_input_tensor_by_name(request, "image_scale").as_numpy()[0]
            
            # 2. 后处理 (根据模型输出,解析检测框、类别、置信度等信息)
            scores = np.max(yolo_output[4:], axis=0)
            score_filter = scores > self.confidence_threshold
            class_indexes = np.argmax(yolo_output[4:], axis=0)[score_filter][:, None]
            scores = scores[score_filter][:, None]
            boxes = yolo_output[:4, score_filter].transpose(1, 0) * image_scale
            
            # 3. 组织响应
            yolo_output_tensor = pb_utils.Tensor("yolo_output", np.concatenate([boxes, class_indexes, scores], axis=-1)[None, :])
            responses.append(pb_utils.InferenceResponse(output_tensors=[yolo_output_tensor]))
            
        return responses
            


    def finalize(self):
        pass