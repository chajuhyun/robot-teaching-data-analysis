"""Jetson smoke test용 더미 1D-CNN을 ONNX로 내보낸다. 입력 (batch, 20행, 28특징) -> 10단계 로짓."""
import torch
import torch.nn as nn
import onnx

T, F, C = 20, 28, 10  # 창 길이, 특징 수, 클래스 수 (실제 모델과 같은 입력 형태)


class DummyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(F, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(64, C),
        )

    def forward(self, x):  # x: (N, T, F)
        return self.net(x.transpose(1, 2))  # Conv1d는 (N, F, T)


m = DummyCNN().eval()
x = torch.randn(1, T, F)
# opset 13: JetPack의 TensorRT 버전이 낮아도 대체로 지원. 문제 생기면 11로 낮춰 본다.
kw = dict(opset_version=13, input_names=["window"], output_names=["logits"])
dyn = {"window": {0: "batch"}, "logits": {0: "batch"}}  # batch 축만 가변

for path, extra in [("dummy_cnn.onnx", {}), ("dummy_cnn_dyn.onnx", dict(dynamic_axes=dyn))]:
    try:  # 새 PyTorch는 기본이 dynamo(onnxscript 필요) -> 기존 방식 사용
        torch.onnx.export(m, x, path, dynamo=False, **kw, **extra)
    except TypeError:  # 옛 PyTorch(Jetson용 휠 등)는 dynamo 인자가 없음
        torch.onnx.export(m, x, path, **kw, **extra)
    onnx.checker.check_model(onnx.load(path))
    print("OK", path, tuple(x.shape), "->", tuple(m(x).shape))
