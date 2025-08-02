"""
A simple walk through of how to calculate total (trainable + non-trainable)
parameters of a simple CNN
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchviz import make_dot
import gc


"""class CONFIG:
    image_size = (64, 64)
    image_channels = 3
    conv_input_features = 16
    conv_output_features = 32
    kernel_size = 5
    pool_size = (2, 2)
    fc1_out = 128
    num_classes = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")"""


class MySimpleCNN(nn.Module):
    def __init__(self, image_size, image_channels, conv_inp_feat,
                 conv_out_feat, kernel_size, pool_size, fc1_out, num_classes):
        super(MySimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(image_channels, conv_inp_feat, kernel_size=kernel_size)
        self.pool = nn.MaxPool2d(pool_size, pool_size)
        self.conv2 = nn.Conv2d(conv_inp_feat, conv_out_feat, kernel_size=kernel_size)

        # Flatten layer
        with torch.no_grad():
            dummy_input = torch.randn(1, image_channels, image_size[0], image_size[1])
            x = self.pool(F.relu(self.conv1(dummy_input)))
            x = self.pool(F.relu(self.conv2(x)))
            flattened_size = x.view(1, -1).size(1)

        self.fc1 = nn.Linear(flattened_size, fc1_out)
        self.fc2 = nn.Linear(fc1_out, num_classes)

    def forward(self, x):
        x1 = self.pool(torch.relu(self.conv1(x)))
        x2 = self.pool(torch.relu(self.conv2(x1)))
        x3 = torch.flatten(x2, 1)
        x4 = F.relu(self.fc1(x3))
        y_cap = self.fc2(x4)
        return y_cap


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def capture_model_parameters(model, device):
    """
    Capture Parameter Breakdown per Layer of the paligemma-weights

    :param device:
    :param model: object

    :return:
    """
    parameter_breakdown = dict()
    total_params = 0
    total_trainable_params = 0
    total_memory = 0

    idx = 1
    for name, param in model.named_parameters():
        print(f"{idx}. Param: {name}, Data type: {param.dtype}")
        num_params = param.numel()
        # Memory Estimation (CPU, 32-bit float)
        if param.dtype == torch.float32 or torch.int32:
            # 32 bits
            bytes_per_param = 4
        if param.dtype == torch.float16:
            bytes_per_param = 2
        if param.dtype == torch.float64 or torch.int64:
            bytes_per_param = 8

        parameter_breakdown[name] = {
            "Total": num_params,
            "Trainable": num_params if param.requires_grad else 0,
            "Memory": num_params * bytes_per_param
        }
        total_params += num_params
        total_trainable_params += num_params if param.requires_grad else 0
        total_memory += num_params * bytes_per_param
        idx += 1

    print("\nParameter Breakdown:")
    for name, counts in parameter_breakdown.items():
        print(f"{name}: Total={counts['Total']}, Trainable={counts['Trainable']}, Memory(Bytes)={counts['Memory']}")

    print(f"\nTotal Parameters via {capture_model_parameters.__name__}(): {total_params}")
    print(f"Total Trainable Parameters: {total_trainable_params}")
    total_memory = total_memory / (1024 * 1024)
    print(f"\nEstimated Memory Consumption on {device}: {total_memory: .3f} MB")


image_size = (64, 64)
image_channels = 3
conv_inp_feat = 16
conv_out_feat = 32
kernel_size = 5
pool_size = 2
fc1_out = 128
num_classes = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MySimpleCNN(image_size, image_channels, conv_inp_feat, conv_out_feat,
                    kernel_size, pool_size, fc1_out, num_classes).to(device)

# Generate dummy input
x = torch.randn(1, image_channels, image_size[0], image_size[1])

# Perform a forward pass
y = model(x)

# Create the graph visualization
dot = make_dot(y, params=dict(model.named_parameters()))

# Save the graph as a PNG image
dot.format = "png"
dot.render("model_graph")

print(f"Total Trainable Parameters via {count_parameters.__name__}(): {count_parameters(model)}")

capture_model_parameters(model, device)

del model
gc.collect()
