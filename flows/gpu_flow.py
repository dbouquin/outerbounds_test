"""
GPU probe and benchmark flow — run with:

  python $HOME/flows/gpu_flow.py run

Steps:
  1. probe    — nvidia-smi + torch CUDA inventory, saved as artifacts
  2. benchmark — CPU vs GPU matrix multiply timing, demonstrates actual speedup
  3. end      — summary
"""

from metaflow import FlowSpec, step, Parameter, current
import time


class GPUProbeFlow(FlowSpec):

    matrix_size = Parameter(
        "matrix_size",
        help="Side length of the square matrices to multiply (larger = more dramatic GPU speedup)",
        default=4096,
        type=int,
    )

    @step
    def start(self):
        print(f"[start] matrix_size={self.matrix_size}")
        self.next(self.probe)

    @step
    def probe(self):
        """Inventory the GPU(s) available on this machine."""
        import subprocess
        import torch

        # nvidia-smi snapshot
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        self.nvidia_smi = result.stdout.strip() if result.returncode == 0 else "nvidia-smi unavailable"

        # torch CUDA inventory
        self.cuda_available = torch.cuda.is_available()
        self.cuda_device_count = torch.cuda.device_count() if self.cuda_available else 0
        self.cuda_device_names = (
            [torch.cuda.get_device_name(i) for i in range(self.cuda_device_count)]
            if self.cuda_available else []
        )
        self.torch_version = torch.__version__
        self.cuda_version = torch.version.cuda if self.cuda_available else "N/A"

        print(f"\n{'='*50}")
        print(f"  PyTorch version : {self.torch_version}")
        print(f"  CUDA version    : {self.cuda_version}")
        print(f"  CUDA available  : {self.cuda_available}")
        print(f"  Device count    : {self.cuda_device_count}")
        for i, name in enumerate(self.cuda_device_names):
            print(f"  Device {i}        : {name}")
        print(f"\n  nvidia-smi:\n  {self.nvidia_smi}")
        print(f"{'='*50}\n")

        if not self.cuda_available:
            print("WARNING: CUDA not available — benchmark will still run but GPU step will use CPU.")

        self.next(self.benchmark)

    @step
    def benchmark(self):
        """
        Multiply two square matrices on CPU then GPU and compare wall-clock time.
        For matrix_size=4096, expect GPU to be 10-100x faster depending on hardware.
        """
        import torch

        n = self.matrix_size
        device_gpu = "cuda" if torch.cuda.is_available() else "cpu"

        # --- CPU ---
        a_cpu = torch.randn(n, n)
        b_cpu = torch.randn(n, n)

        # Warm up (avoids timing library loading)
        _ = torch.matmul(a_cpu[:64, :64], b_cpu[:64, :64])

        t0 = time.perf_counter()
        c_cpu = torch.matmul(a_cpu, b_cpu)
        self.cpu_time_s = time.perf_counter() - t0
        print(f"[benchmark] CPU  matmul {n}x{n}: {self.cpu_time_s:.3f}s")

        # --- GPU ---
        a_gpu = a_cpu.to(device_gpu)
        b_gpu = b_cpu.to(device_gpu)

        if device_gpu == "cuda":
            torch.cuda.synchronize()  # required for accurate GPU timing

        t0 = time.perf_counter()
        c_gpu = torch.matmul(a_gpu, b_gpu)
        if device_gpu == "cuda":
            torch.cuda.synchronize()
        self.gpu_time_s = time.perf_counter() - t0
        print(f"[benchmark] GPU  matmul {n}x{n}: {self.gpu_time_s:.3f}s")

        self.speedup = self.cpu_time_s / self.gpu_time_s if self.gpu_time_s > 0 else 1.0
        self.benchmark_device = device_gpu

        # Sanity check: results should be numerically close
        self.results_match = torch.allclose(c_cpu, c_gpu.cpu(), atol=1e-3)
        print(f"[benchmark] Results match (CPU vs GPU): {self.results_match}")

        self.next(self.end)

    @step
    def end(self):
        print(f"\n{'='*50}")
        print(f"  Run             : {current.flow_name} / {current.run_id}")
        print(f"  PyTorch         : {self.torch_version}")
        print(f"  CUDA            : {self.cuda_version}")
        print(f"  Devices         : {self.cuda_device_names or ['CPU only']}")
        print(f"  nvidia-smi      : {self.nvidia_smi}")
        print(f"\n  Matrix size     : {self.matrix_size} x {self.matrix_size}")
        print(f"  CPU time        : {self.cpu_time_s:.3f}s")
        print(f"  GPU time        : {self.gpu_time_s:.3f}s  (device: {self.benchmark_device})")
        print(f"  Speedup         : {self.speedup:.1f}x")
        print(f"  Results match   : {self.results_match}")
        print(f"{'='*50}\n")
        print("Inspect artifacts later with:")
        print(f"  from metaflow import Flow")
        print(f"  run = Flow('{current.flow_name}').latest_run")
        print(f"  print(run['end'].task.data.speedup)")


if __name__ == "__main__":
    GPUProbeFlow()