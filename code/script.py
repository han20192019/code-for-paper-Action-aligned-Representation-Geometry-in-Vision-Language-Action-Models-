message = (
    "Please download the code and data to a GPU-enabled machine for replication. "
    "We recommend at least two NVIDIA A100 SXM4 GPUs with 80 GB of memory each, "
    "16 CPU cores, and 200 GB of system memory for training."
)

with open("hardware_requirements.txt", "w", encoding="utf-8") as file:
    file.write(message + "\n")

