
from PIL import Image
import numpy as np
import triton_python_backend_utils as pb_utils
from io import BytesIO

class TritonPythonModel:

    def initialize(self, args):
        pass

    def execute(self, requests):
        responses = []
        for request in requests:
            # 1. 图片进行解码
            image_data = pb_utils.get_input_tensor_by_name(request, "image_data").as_numpy()[0]
            image_buffer = BytesIO(image_data.tobytes())
            image_data = Image.open(image_buffer).convert("RGB")

            if image_data is None:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(
                        "Failed to decode image data",
                        pb_utils.TritonError.ERROR_INVALID_ARGUMENT
                    )
                )
                responses.append(response)
                continue

            image_data_input = np.zeros((640, 640, 3), dtype=np.uint8)

            # 2. 图片缩放 (保持纵横比,将长边调整为640)
            width, height = image_data.size
            max_size = max(height, width)
            scale = 640 / max_size
            new_height = int(height * scale)
            new_width = int(width * scale)
            image_data_input[:new_height, :new_width, :] = np.array(image_data.resize((new_width, new_height)))

            # 保存图片
            # Image.fromarray(image_data_input).save("/root/tmps/image_data_input.jpg")

            # 3. 图片归一化 (将像素值归一化到[0, 1])
            image_data_input = image_data_input.astype(np.float32) / 255.0
            image_data_input = image_data_input.transpose(2, 0, 1)

            response = pb_utils.InferenceResponse(
                output_tensors=[
                    pb_utils.Tensor("yolo_input_data", image_data_input[None, :]),
                    pb_utils.Tensor("image_scale", np.array([[scale]], dtype=np.float32))
                ]
            )
            responses.append(response)
        
        return responses
            

    def finalize(self):
        pass
